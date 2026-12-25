import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Brain,
  Database,
  Download,
  ExternalLink,
  Eye,
  Filter,
  LoaderCircle,
  Pencil,
  Plus,
  RefreshCw,
  Sparkles,
  Trash2,
  X,
  ZoomIn,
} from 'lucide-react'
import {
  deleteFeedbackSample,
  deleteNegativeMemory,
  downloadFlywheelExport,
  fetchEvidenceUrl,
  listFeedbackSamples,
  listNegativeMemories,
  upsertNegativeMemory,
  type FeedbackSample,
  type NegativeMemory,
} from './api'
import { EvidenceImg } from './AlertsPanel'
import { localizeLabel } from './DetectionOverlay'
import { Pagination } from './Pagination'
import {
  Badge,
  CopyButton,
  Drawer,
  Empty,
  ImageLightbox,
  relativeTime,
  time,
  useConsole,
} from './ui'

type ExportFormat = 'yolo' | 'coco' | 'vlm_jsonl'

const VERDICT_FILTERS: readonly { value: string; label: string }[] = [
  { value: '', label: '全部样本' },
  { value: 'confirmed', label: '正样本（真警）' },
  { value: 'false_positive', label: '负样本（误报）' },
]

const SOURCE_FILTERS: readonly { value: string; label: string }[] = [
  { value: '', label: '全部来源' },
  { value: 'human_triage', label: '人工回流' },
  { value: 'auto_hard_negative', label: 'VLM 自动挖掘' },
]

const MEMORY_EXAMPLES: readonly string[] = [
  '画面右下角广告牌上的人形图案不是真实入侵，应判为正常',
  '玻璃反光或地面水渍倒影不应判定为明火或烟雾异常',
  '夜间红外补光导致的白色圆形光斑属于正常光学现象',
]

type LightboxState = {
  src: string
  alt: string
  title?: string
  altSrc?: string
  altLabel?: string
  origLabel?: string
}

export default function DataFlywheel() {
  const { data, notice, navigate, confirm } = useConsole()
  const [tab, setTab] = useState<'samples' | 'memories'>('samples')
  const [loading, setLoading] = useState(true)

  // Samples state
  const [samples, setSamples] = useState<FeedbackSample[]>([])
  const [sampleTotal, setSampleTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(12)
  const [verdictFilter, setVerdictFilter] = useState('')
  const [sourceFilter, setSourceFilter] = useState('')
  const [exportingFmts, setExportingFmts] = useState<Set<ExportFormat>>(new Set())
  const [checkedSampleIds, setCheckedSampleIds] = useState<Set<string>>(new Set())
  const [deletingSampleIds, setDeletingSampleIds] = useState<Set<string>>(new Set())
  const [batchDeleting, setBatchDeleting] = useState(false)

  // Sample detail drawer & lightbox
  const [selectedSample, setSelectedSample] = useState<FeedbackSample | null>(null)
  const [sampleViewMode, setSampleViewMode] = useState<'full' | 'annotated'>('full')
  const [lightbox, setLightbox] = useState<LightboxState | null>(null)

  // Memories state
  const [memories, setMemories] = useState<NegativeMemory[]>([])
  const [editingMemory, setEditingMemory] = useState<NegativeMemory | null>(null)
  const [ruleInput, setRuleInput] = useState('')
  const [streamInput, setStreamInput] = useState('')
  const [algoInput, setAlgoInput] = useState('')
  const [memorySubmitting, setMemorySubmitting] = useState(false)
  const [togglingMemoryIds, setTogglingMemoryIds] = useState<Set<string>>(new Set())
  const [deletingMemoryIds, setDeletingMemoryIds] = useState<Set<string>>(new Set())

  const listTopRef = useRef<HTMLDivElement>(null)
  const memoryFormRef = useRef<HTMLFormElement>(null)
  const reqSeqRef = useRef(0)

  const algoNameMap = useMemo(
    () => new Map(data.algorithms.map((a) => [a.id, a.name])),
    [data.algorithms],
  )
  const streamNameMap = useMemo(
    () => new Map(data.streams.map((s) => [s.id, s.name])),
    [data.streams],
  )

  const loadAll = useCallback(async () => {
    const seq = ++reqSeqRef.current
    setLoading(true)
    try {
      const [sRes, mRes] = await Promise.all([
        listFeedbackSamples({
          verdict: verdictFilter || undefined,
          source: sourceFilter || undefined,
          page,
          page_size: pageSize,
        }),
        listNegativeMemories(),
      ])
      if (seq !== reqSeqRef.current) return
      setSamples(sRes.items)
      setSampleTotal(sRes.total)
      setMemories(mRes.items)
    } catch (e) {
      if (seq !== reqSeqRef.current) return
      notice(e instanceof Error ? e.message : '加载数据飞轮失败', 'error')
    } finally {
      if (seq === reqSeqRef.current) setLoading(false)
    }
  }, [verdictFilter, sourceFilter, page, pageSize, notice])

  useEffect(() => {
    void loadAll()
  }, [loadAll])

  // Clear batch selection when page, filters, or tab changes
  useEffect(() => {
    setCheckedSampleIds(new Set())
  }, [page, pageSize, verdictFilter, sourceFilter, tab])

  const doExport = async (fmt: ExportFormat) => {
    if (exportingFmts.has(fmt)) return
    setExportingFmts((prev) => {
      const next = new Set(prev)
      next.add(fmt)
      return next
    })
    try {
      await downloadFlywheelExport(fmt, verdictFilter || undefined)
      const label = fmt === 'yolo' ? 'YOLO ZIP' : fmt === 'coco' ? 'COCO ZIP' : 'VLM SFT JSONL'
      notice(`已导出 ${label} 训练数据包`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : '导出失败', 'error')
    } finally {
      setExportingFmts((prev) => {
        const next = new Set(prev)
        next.delete(fmt)
        return next
      })
    }
  }

  const openSampleDetail = (sample: FeedbackSample) => {
    setSelectedSample(sample)
    setSampleViewMode(sample.evidence?.annotated ? 'annotated' : 'full')
  }

  const openSampleLightbox = async (sample: FeedbackSample) => {
    const titleBase = `${sample.stream_name || sample.pipeline_id || sample.alert_id} · ${
      sample.verdict === 'confirmed' ? '正样本' : '负样本'
    }`
    try {
      const fullPath = sample.evidence?.full
      const annPath = sample.evidence?.annotated
      if (fullPath && annPath) {
        const [fullUrl, annUrl] = await Promise.all([
          fetchEvidenceUrl(fullPath),
          fetchEvidenceUrl(annPath),
        ])
        if (sampleViewMode === 'annotated') {
          setLightbox({
            src: fullUrl,
            altSrc: annUrl,
            origLabel: '全景原图',
            altLabel: '标注框图',
            alt: '样本证据图',
            title: titleBase,
          })
        } else {
          setLightbox({
            src: annUrl,
            altSrc: fullUrl,
            origLabel: '标注框图',
            altLabel: '全景原图',
            alt: '样本证据图',
            title: titleBase,
          })
        }
        return
      }
      const singlePath = sampleViewMode === 'annotated' ? annPath || fullPath : fullPath || annPath
      if (singlePath) {
        const url = await fetchEvidenceUrl(singlePath)
        setLightbox({ src: url, alt: '样本证据图', title: titleBase })
      }
    } catch {
      notice('加载样本高清图失败', 'error')
    }
  }

  const removeSample = async (sample: FeedbackSample) => {
    if (deletingSampleIds.has(sample.id)) return
    const ok = await confirm({
      title: '删除困难样本',
      message: `确定要永久删除样本「${sample.stream_name || sample.pipeline_id || sample.alert_id}」吗？`,
      impacts: [
        '删除后该条训练样本将从数据飞轮池移除，无法用于后续训练集导出',
        '关联的历史告警记录本身不会被删除',
      ],
      confirmText: '确认删除',
      tone: 'danger',
    })
    if (!ok) return

    setDeletingSampleIds((prev) => {
      const next = new Set(prev)
      next.add(sample.id)
      return next
    })
    try {
      await deleteFeedbackSample(sample.id)
      setCheckedSampleIds((prev) => {
        if (!prev.has(sample.id)) return prev
        const next = new Set(prev)
        next.delete(sample.id)
        return next
      })
      setSelectedSample((cur) => (cur?.id === sample.id ? null : cur))
      notice('已删除该困难样本', 'success')
      await loadAll()
    } catch (err) {
      notice(err instanceof Error ? err.message : '删除样本失败', 'error')
    } finally {
      setDeletingSampleIds((prev) => {
        const next = new Set(prev)
        next.delete(sample.id)
        return next
      })
    }
  }

  const handleBatchDeleteSamples = async () => {
    const ids = Array.from(checkedSampleIds)
    if (!ids.length || batchDeleting) return
    const ok = await confirm({
      title: '批量删除困难样本',
      message: `确定要永久删除已勾选的 ${ids.length} 条困难样本吗？此操作无法撤销。`,
      impacts: [
        `共 ${ids.length} 条训练样本将从数据飞轮池移除`,
        '已导出的离线训练包不受影响',
      ],
      confirmText: `确认删除 (${ids.length})`,
      tone: 'danger',
    })
    if (!ok) return

    setBatchDeleting(true)
    try {
      const results = await Promise.allSettled(ids.map((id) => deleteFeedbackSample(id)))
      const succeeded = results.filter((r) => r.status === 'fulfilled').length
      const failed = results.length - succeeded
      setCheckedSampleIds(new Set())
      if (selectedSample && ids.includes(selectedSample.id)) {
        setSelectedSample(null)
      }
      if (failed === 0) {
        notice(`已批量删除 ${succeeded} 条困难样本`, 'success')
      } else {
        notice(`已删除 ${succeeded} 条样本，另有 ${failed} 条删除失败`, 'error')
      }
      await loadAll()
    } finally {
      setBatchDeleting(false)
    }
  }

  const startEditMemory = (m: NegativeMemory) => {
    setEditingMemory(m)
    setRuleInput(m.rule)
    setStreamInput(m.stream_id ?? '')
    setAlgoInput(m.algorithm_id ?? '')
    memoryFormRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  const cancelEditMemory = () => {
    setEditingMemory(null)
    setRuleInput('')
    setStreamInput('')
    setAlgoInput('')
  }

  const saveMemory = async (e: React.FormEvent) => {
    e.preventDefault()
    const trimmed = ruleInput.trim()
    if (!trimmed || memorySubmitting) return
    setMemorySubmitting(true)
    try {
      await upsertNegativeMemory({
        id: editingMemory?.id,
        rule: trimmed,
        stream_id: streamInput || null,
        algorithm_id: algoInput || null,
        enabled: editingMemory ? editingMemory.enabled : true,
      })
      const wasEditing = Boolean(editingMemory)
      cancelEditMemory()
      notice(
        wasEditing
          ? '防误报提示记忆已更新'
          : '防误报记忆已生效，将自动注入后续 VLM 复核 Prompt',
        'success',
      )
      await loadAll()
    } catch (err) {
      notice(err instanceof Error ? err.message : '保存失败', 'error')
    } finally {
      setMemorySubmitting(false)
    }
  }

  const toggleMemory = async (m: NegativeMemory) => {
    if (togglingMemoryIds.has(m.id)) return
    setTogglingMemoryIds((prev) => {
      const next = new Set(prev)
      next.add(m.id)
      return next
    })
    try {
      await upsertNegativeMemory({
        id: m.id,
        rule: m.rule,
        stream_id: m.stream_id ?? null,
        algorithm_id: m.algorithm_id ?? null,
        enabled: !m.enabled,
      })
      notice(m.enabled ? '已停用该防误报规则' : '已启用该防误报规则', 'success')
      await loadAll()
    } catch (err) {
      notice(err instanceof Error ? err.message : '切换失败', 'error')
    } finally {
      setTogglingMemoryIds((prev) => {
        const next = new Set(prev)
        next.delete(m.id)
        return next
      })
    }
  }

  const removeMemory = async (m: NegativeMemory) => {
    if (deletingMemoryIds.has(m.id)) return
    const ok = await confirm({
      title: '删除防误报规则',
      message: '确定要永久删除这条防误报提示记忆吗？',
      impacts: [
        `规则内容：${m.rule.length > 60 ? `${m.rule.slice(0, 60)}…` : m.rule}`,
        '删除后后续 VLM 复核将不再注入该条排除提示，可能导致同类误报重新出现',
      ],
      confirmText: '确认删除',
      tone: 'danger',
    })
    if (!ok) return

    setDeletingMemoryIds((prev) => {
      const next = new Set(prev)
      next.add(m.id)
      return next
    })
    try {
      await deleteNegativeMemory(m.id)
      if (editingMemory?.id === m.id) cancelEditMemory()
      notice('已删除防误报提示记忆', 'success')
      await loadAll()
    } catch (err) {
      notice(err instanceof Error ? err.message : '删除失败', 'error')
    } finally {
      setDeletingMemoryIds((prev) => {
        const next = new Set(prev)
        next.delete(m.id)
        return next
      })
    }
  }

  const toggleSampleCheck = (id: string) => {
    setCheckedSampleIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const allSamplesChecked =
    samples.length > 0 && samples.every((s) => checkedSampleIds.has(s.id))
  const toggleSelectAllSamples = () => {
    if (allSamplesChecked) {
      setCheckedSampleIds(new Set())
    } else {
      setCheckedSampleIds(new Set(samples.map((s) => s.id)))
    }
  }

  const exportScopeText =
    verdictFilter === 'confirmed'
      ? '导出范围：仅真警正样本'
      : verdictFilter === 'false_positive'
        ? '导出范围：仅误报负样本'
        : '导出范围：全部正/负样本'

  return (
    <div className="stack">
      <div className="row-between" style={{ flexWrap: 'wrap', gap: 10 }}>
        <div className="tabs" role="tablist">
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={tab === 'samples'}
            onClick={() => setTab('samples')}
          >
            <Database size={14} />
            困难样本池 ({sampleTotal})
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={tab === 'memories'}
            onClick={() => setTab('memories')}
          >
            <Brain size={14} />
            防误报提示记忆 ({memories.length})
          </button>
        </div>

        <div className="row" style={{ gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
          {tab === 'samples' && (
            <>
              <button
                type="button"
                className="primary btn-sm"
                disabled={exportingFmts.has('yolo') || sampleTotal === 0}
                onClick={() => void doExport('yolo')}
                title={`${exportScopeText}${sourceFilter ? '（按样本类型联动，不区分来源）' : ''}`}
              >
                {exportingFmts.has('yolo') ? (
                  <LoaderCircle size={14} className="animate-spin" />
                ) : (
                  <Download size={14} />
                )}
                {exportingFmts.has('yolo') ? 'YOLO 打包中…' : '导出 YOLO ZIP'}
              </button>
              <button
                type="button"
                className="btn-sm"
                disabled={exportingFmts.has('coco') || sampleTotal === 0}
                onClick={() => void doExport('coco')}
                title={`${exportScopeText}${sourceFilter ? '（按样本类型联动，不区分来源）' : ''}`}
              >
                {exportingFmts.has('coco') ? (
                  <LoaderCircle size={14} className="animate-spin" />
                ) : (
                  <Download size={14} />
                )}
                {exportingFmts.has('coco') ? 'COCO 打包中…' : '导出 COCO ZIP'}
              </button>
              <button
                type="button"
                className="btn-sm"
                disabled={exportingFmts.has('vlm_jsonl') || sampleTotal === 0}
                onClick={() => void doExport('vlm_jsonl')}
                title={`${exportScopeText}${sourceFilter ? '（按样本类型联动，不区分来源）' : ''}`}
              >
                {exportingFmts.has('vlm_jsonl') ? (
                  <LoaderCircle size={14} className="animate-spin" />
                ) : (
                  <Download size={14} />
                )}
                {exportingFmts.has('vlm_jsonl') ? 'JSONL 打包中…' : '导出 VLM SFT JSONL'}
              </button>
            </>
          )}
          <button
            type="button"
            className="ghost btn-sm"
            disabled={loading}
            title="刷新数据"
            aria-label="刷新数据"
            onClick={() => void loadAll()}
          >
            <RefreshCw size={14} className={loading ? 'animate-spin' : undefined} />
          </button>
        </div>
      </div>

      {tab === 'samples' ? (
        <>
          {/* Orthogonal Sample Filters + Export Scope Info + Select All */}
          <section ref={listTopRef} className="surface stack" style={{ gap: 10 }}>
            <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
              <div className="row" style={{ gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                <Filter size={14} className="muted" />
                <span className="muted" style={{ fontSize: 12 }}>
                  样本类型：
                </span>
                {VERDICT_FILTERS.map((f) => (
                  <button
                    key={`vf-${f.value || 'all'}`}
                    type="button"
                    className={verdictFilter === f.value ? 'primary btn-sm pill' : 'ghost btn-sm pill'}
                    onClick={() => {
                      setVerdictFilter(f.value)
                      setPage(1)
                    }}
                  >
                    {f.label}
                  </button>
                ))}
              </div>

              <div className="row" style={{ gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                <span className="muted" style={{ fontSize: 12 }}>
                  {exportScopeText}
                  {sourceFilter ? '（导出与样本类型联动，不含来源过滤）' : ''}
                </span>
                {samples.length > 0 && (
                  <label
                    className="row"
                    style={{
                      gap: 6,
                      fontSize: 12.5,
                      cursor: 'pointer',
                      padding: '4px 10px',
                      borderRadius: 8,
                      border: '1px solid var(--sep)',
                      background: allSamplesChecked ? 'var(--accent-soft)' : 'var(--surface-2)',
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={allSamplesChecked}
                      onChange={toggleSelectAllSamples}
                    />
                    <span>全选本页 ({samples.length})</span>
                  </label>
                )}
              </div>
            </div>

            <div className="row" style={{ gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              <span className="muted" style={{ fontSize: 12, paddingLeft: 20 }}>
                样本来源：
              </span>
              {SOURCE_FILTERS.map((f) => (
                <button
                  key={`sf-${f.value || 'all'}`}
                  type="button"
                  className={sourceFilter === f.value ? 'primary btn-sm pill' : 'ghost btn-sm pill'}
                  onClick={() => {
                    setSourceFilter(f.value)
                    setPage(1)
                  }}
                >
                  {f.label}
                </button>
              ))}
            </div>

            {checkedSampleIds.size > 0 && (
              <div
                className="row-between"
                style={{
                  padding: '8px 12px',
                  borderRadius: 10,
                  background: 'var(--danger-soft)',
                  border: '1px solid rgba(239, 68, 68, 0.22)',
                  flexWrap: 'wrap',
                  gap: 8,
                }}
              >
                <span style={{ fontSize: 13 }}>
                  已勾选 <strong>{checkedSampleIds.size}</strong> 条困难样本
                </span>
                <div className="row" style={{ gap: 6 }}>
                  <button
                    type="button"
                    className="danger btn-sm"
                    disabled={batchDeleting}
                    onClick={() => void handleBatchDeleteSamples()}
                  >
                    {batchDeleting ? (
                      <LoaderCircle size={13} className="animate-spin" />
                    ) : (
                      <Trash2 size={13} />
                    )}
                    批量删除 ({checkedSampleIds.size})
                  </button>
                  <button
                    type="button"
                    className="ghost btn-sm"
                    disabled={batchDeleting}
                    onClick={() => setCheckedSampleIds(new Set())}
                  >
                    取消选择
                  </button>
                </div>
              </div>
            )}
          </section>

          {loading ? (
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fill, minmax(270px, 1fr))',
                gap: 12,
              }}
            >
              {Array.from({ length: 6 }).map((_, idx) => (
                <div key={idx} className="surface" style={{ padding: 0, overflow: 'hidden' }}>
                  <div className="skeleton-box" style={{ height: 150, borderRadius: 0 }} />
                  <div style={{ padding: 12 }} className="stack">
                    <div className="skeleton-box" style={{ height: 16, width: '60%' }} />
                    <div className="skeleton-box" style={{ height: 14, width: '85%' }} />
                    <div className="skeleton-box" style={{ height: 26, width: '100%' }} />
                  </div>
                </div>
              ))}
            </div>
          ) : samples.length === 0 ? (
            <section className="surface">
              <Empty
                title="暂无回流样本"
                description={
                  verdictFilter || sourceFilter
                    ? '当前筛选组合下暂无匹配样本，可切换筛选条件查看'
                    : '在告警复核中心确认真警或标记误报后，高价值困难样本将自动沉淀至此'
                }
                action={
                  verdictFilter || sourceFilter ? (
                    <button
                      type="button"
                      className="primary btn-sm"
                      onClick={() => {
                        setVerdictFilter('')
                        setSourceFilter('')
                        setPage(1)
                      }}
                    >
                      查看全部样本
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="primary btn-sm"
                      onClick={() => navigate('#alerts')}
                    >
                      前往告警复核中心
                    </button>
                  )
                }
              />
            </section>
          ) : (
            <>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fill, minmax(270px, 1fr))',
                  gap: 12,
                }}
              >
                {samples.map((s) => {
                  const checked = checkedSampleIds.has(s.id)
                  const deleting = deletingSampleIds.has(s.id)
                  return (
                    <article
                      key={s.id}
                      className="surface"
                      style={{
                        padding: 0,
                        overflow: 'hidden',
                        display: 'flex',
                        flexDirection: 'column',
                        border: checked ? '1.5px solid var(--accent)' : undefined,
                      }}
                    >
                      <div
                        style={{ position: 'relative', height: 156, cursor: 'pointer' }}
                        onClick={() => openSampleDetail(s)}
                      >
                        <EvidenceImg
                          src={s.evidence?.annotated || s.evidence?.full}
                          alt={s.id}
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
                            aria-label={`选择样本 ${s.id}`}
                            checked={checked}
                            onChange={() => toggleSampleCheck(s.id)}
                          />
                        </label>
                        {typeof s.score === 'number' && (
                          <span
                            style={{
                              position: 'absolute',
                              bottom: 8,
                              right: 8,
                              fontSize: 11,
                              padding: '2px 7px',
                              borderRadius: 999,
                              background: 'rgba(15,23,42,0.78)',
                              color: '#f8fafc',
                            }}
                          >
                            置信度 {(s.score * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>

                      <div
                        style={{
                          padding: 12,
                          display: 'flex',
                          flexDirection: 'column',
                          gap: 8,
                          flex: 1,
                        }}
                      >
                        <div className="row-between" style={{ gap: 6 }}>
                          <Badge tone={s.verdict === 'confirmed' ? 'danger' : 'success'}>
                            {s.verdict === 'confirmed' ? '正样本 (真警)' : '负样本 (误报)'}
                          </Badge>
                          <Badge tone="neutral">
                            {s.source === 'auto_hard_negative' ? 'VLM 自动挖掘' : '人工回流'}
                          </Badge>
                        </div>

                        <div
                          style={{
                            fontSize: 13.5,
                            fontWeight: 600,
                            cursor: 'pointer',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                          title={s.stream_name || s.pipeline_id || s.alert_id}
                          onClick={() => openSampleDetail(s)}
                        >
                          {s.stream_name || s.pipeline_id || s.alert_id}
                        </div>

                        {(s.corrected_label || s.note || s.vlm_reason || s.vlm_description) && (
                          <div
                            className="muted"
                            style={{
                              fontSize: 12,
                              display: '-webkit-box',
                              WebkitLineClamp: 2,
                              WebkitBoxOrient: 'vertical',
                              overflow: 'hidden',
                            }}
                          >
                            {s.corrected_label
                              ? `修正类: ${localizeLabel(s.corrected_label)} (${s.corrected_label})${
                                  s.note || s.vlm_reason || s.vlm_description ? ' · ' : ''
                                }`
                              : ''}
                            {s.note || s.vlm_reason || s.vlm_description}
                          </div>
                        )}

                        <div
                          className="row-between"
                          style={{ marginTop: 'auto', paddingTop: 6, borderTop: '1px solid var(--sep)' }}
                        >
                          <span className="muted" style={{ fontSize: 11 }} title={time(s.created)}>
                            {relativeTime(s.created)}
                          </span>
                          <div className="row" style={{ gap: 4 }}>
                            <button
                              type="button"
                              className="ghost btn-sm"
                              onClick={() => openSampleDetail(s)}
                            >
                              <Eye size={13} /> 详情
                            </button>
                            <button
                              type="button"
                              className="ghost danger-ghost btn-sm"
                              disabled={deleting}
                              title="删除样本"
                              aria-label="删除样本"
                              onClick={() => void removeSample(s)}
                            >
                              {deleting ? (
                                <LoaderCircle size={13} className="animate-spin" />
                              ) : (
                                <Trash2 size={13} />
                              )}
                            </button>
                          </div>
                        </div>
                      </div>
                    </article>
                  )
                })}
              </div>

              <Pagination
                total={sampleTotal}
                page={page}
                pageSize={pageSize}
                label="困难样本"
                scrollTargetRef={listTopRef}
                onPageChange={setPage}
                onPageSizeChange={(sz) => {
                  setPageSize(sz)
                  setPage(1)
                }}
              />
            </>
          )}
        </>
      ) : (
        <div className="stack">
          <form
            ref={memoryFormRef}
            onSubmit={saveMemory}
            className="surface stack"
            style={{
              gap: 12,
              borderColor: editingMemory ? 'var(--accent)' : undefined,
              boxShadow: editingMemory ? '0 0 0 2px var(--accent-soft)' : undefined,
            }}
          >
            <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
              <div className="row" style={{ gap: 8 }}>
                <strong style={{ fontSize: 14 }}>
                  {editingMemory ? '编辑防误报提示记忆' : '新增防误报提示记忆'}
                </strong>
                {editingMemory && <Badge tone="info">编辑模式</Badge>}
              </div>
              {editingMemory && (
                <button type="button" className="ghost btn-sm" onClick={cancelEditMemory}>
                  <X size={13} /> 取消编辑
                </button>
              )}
            </div>

            <div className="stack" style={{ gap: 10 }}>
              <label className="field">
                <span>排除规则描述</span>
                <input
                  value={ruleInput}
                  onChange={(e) => setRuleInput(e.target.value)}
                  placeholder="例如：画面右下角广告牌上的人形图案不是真实入侵，应判为正常"
                  required
                />
              </label>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
                  gap: 10,
                  alignItems: 'end',
                }}
              >
                <label className="field">
                  <span>生效点位</span>
                  <select value={streamInput} onChange={(e) => setStreamInput(e.target.value)}>
                    <option value="">全局生效</option>
                    {data.streams.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  <span>生效算法</span>
                  <select value={algoInput} onChange={(e) => setAlgoInput(e.target.value)}>
                    <option value="">全部算法</option>
                    {data.algorithms.map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.name}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="row" style={{ gap: 8, justifyContent: 'flex-end' }}>
                  {editingMemory && (
                    <button
                      type="button"
                      className="btn-sm"
                      disabled={memorySubmitting}
                      onClick={cancelEditMemory}
                    >
                      取消
                    </button>
                  )}
                  <button
                    type="submit"
                    className="primary btn-sm"
                    disabled={memorySubmitting || !ruleInput.trim()}
                  >
                    {memorySubmitting ? (
                      <LoaderCircle size={14} className="animate-spin" />
                    ) : editingMemory ? (
                      <Pencil size={14} />
                    ) : (
                      <Plus size={14} />
                    )}
                    {editingMemory ? '保存修改' : '添加规则'}
                  </button>
                </div>
              </div>
            </div>
          </form>

          {loading ? (
            <section className="surface stack" style={{ gap: 8 }}>
              {Array.from({ length: 4 }).map((_, idx) => (
                <div key={idx} className="skeleton-box" style={{ height: 58, width: '100%' }} />
              ))}
            </section>
          ) : memories.length === 0 ? (
            <section className="surface stack" style={{ gap: 14 }}>
              <Empty
                title="暂无防误报提示记忆"
                description="当 VLM 复核反复将某类固定背景误判为异常时，可在此沉淀自然语言排除规则，系统将自动注入对应点位/算法的复核 Prompt。"
              />
              <div
                style={{
                  padding: '12px 14px',
                  borderRadius: 12,
                  background: 'var(--surface-2)',
                  border: '1px solid var(--sep)',
                }}
                className="stack"
              >
                <div className="row" style={{ gap: 6, fontSize: 12.5, fontWeight: 600 }}>
                  <Sparkles size={14} style={{ color: 'var(--accent)' }} />
                  <span>编写示例（点击可直接填入上方输入框）</span>
                </div>
                <div className="stack" style={{ gap: 6 }}>
                  {MEMORY_EXAMPLES.map((ex) => (
                    <button
                      key={ex}
                      type="button"
                      className="ghost btn-sm"
                      style={{
                        justifyContent: 'flex-start',
                        textAlign: 'left',
                        whiteSpace: 'normal',
                        height: 'auto',
                        padding: '6px 10px',
                        border: '1px dashed var(--sep-strong)',
                      }}
                      onClick={() => setRuleInput(ex)}
                    >
                      “{ex}”
                    </button>
                  ))}
                </div>
              </div>
            </section>
          ) : (
            <section className="surface stack" style={{ gap: 8 }}>
              {memories.map((m) => {
                const isEditingRow = editingMemory?.id === m.id
                const toggling = togglingMemoryIds.has(m.id)
                const deleting = deletingMemoryIds.has(m.id)
                const streamLabel =
                  m.stream_name ||
                  (m.stream_id ? streamNameMap.get(m.stream_id) ?? m.stream_id : '全局')
                const algoLabel = m.algorithm_id
                  ? algoNameMap.get(m.algorithm_id) ?? m.algorithm_id
                  : '全部算法'

                return (
                  <div
                    key={m.id}
                    className="row-between"
                    style={{
                      padding: '11px 13px',
                      borderRadius: 10,
                      border: `1px solid ${isEditingRow ? 'var(--accent)' : 'var(--sep)'}`,
                      background: isEditingRow ? 'var(--accent-soft)' : undefined,
                      opacity: m.enabled ? 1 : 0.62,
                      gap: 12,
                      flexWrap: 'wrap',
                    }}
                  >
                    <div className="stack" style={{ gap: 4, flex: '1 1 320px', minWidth: 0 }}>
                      <div style={{ fontSize: 13.5, fontWeight: 500, wordBreak: 'break-word' }}>
                        {m.rule}
                      </div>
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        <Badge tone={m.enabled ? 'success' : 'neutral'}>
                          {m.enabled ? '生效中' : '已停用'}
                        </Badge>
                        {isEditingRow && <Badge tone="info">正在编辑</Badge>}
                        <span className="muted" style={{ fontSize: 12 }}>
                          点位：{streamLabel} · 算法：
                          <span title={m.algorithm_id ?? undefined}>{algoLabel}</span> ·{' '}
                          <span title={time(m.created)}>{relativeTime(m.created)}</span>
                        </span>
                      </div>
                    </div>
                    <div className="row" style={{ gap: 6, flexShrink: 0 }}>
                      <button
                        type="button"
                        className="ghost btn-sm"
                        disabled={toggling || deleting}
                        onClick={() => startEditMemory(m)}
                      >
                        <Pencil size={13} /> 编辑
                      </button>
                      <button
                        type="button"
                        className="ghost btn-sm"
                        disabled={toggling || deleting}
                        onClick={() => void toggleMemory(m)}
                      >
                        {toggling && <LoaderCircle size={13} className="animate-spin" />}
                        {m.enabled ? '停用' : '启用'}
                      </button>
                      <button
                        type="button"
                        className="ghost danger-ghost btn-sm"
                        disabled={toggling || deleting}
                        title="删除规则"
                        aria-label="删除规则"
                        onClick={() => void removeMemory(m)}
                      >
                        {deleting ? (
                          <LoaderCircle size={13} className="animate-spin" />
                        ) : (
                          <Trash2 size={13} />
                        )}
                      </button>
                    </div>
                  </div>
                )
              })}
            </section>
          )}
        </div>
      )}

      {/* Sample Detail Drawer */}
      {selectedSample && (
        <Drawer
          title={`困难样本详情 · ${selectedSample.stream_name || selectedSample.pipeline_id || selectedSample.alert_id}`}
          subtitle={`样本 ID：${selectedSample.id} · ${time(selectedSample.created)}`}
          width={680}
          close={() => setSelectedSample(null)}
          headerExtra={
            selectedSample.alert_id ? (
              <button
                type="button"
                className="btn-sm"
                onClick={() => {
                  const target = selectedSample.alert_id
                  setSelectedSample(null)
                  navigate(`#alerts/${encodeURIComponent(target)}`)
                }}
              >
                <ExternalLink size={13} /> 去告警中心查看
              </button>
            ) : undefined
          }
        >
          <div className="stack" style={{ gap: 14 }}>
            <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
              <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                <Badge tone={selectedSample.verdict === 'confirmed' ? 'danger' : 'success'}>
                  {selectedSample.verdict === 'confirmed' ? '正样本（真警）' : '负样本（误报）'}
                </Badge>
                <Badge tone="neutral">
                  {selectedSample.source === 'auto_hard_negative' ? 'VLM 自动挖掘' : '人工回流'}
                </Badge>
                {typeof selectedSample.score === 'number' && (
                  <Badge tone="info">置信度 {(selectedSample.score * 100).toFixed(1)}%</Badge>
                )}
              </div>
              <div className="row" style={{ gap: 6 }}>
                {selectedSample.evidence?.full && selectedSample.evidence?.annotated && (
                  <div className="tabs" role="tablist">
                    <button
                      type="button"
                      role="tab"
                      className="tab-btn"
                      aria-selected={sampleViewMode === 'annotated'}
                      onClick={() => setSampleViewMode('annotated')}
                    >
                      标注框图
                    </button>
                    <button
                      type="button"
                      role="tab"
                      className="tab-btn"
                      aria-selected={sampleViewMode === 'full'}
                      onClick={() => setSampleViewMode('full')}
                    >
                      全景原图
                    </button>
                  </div>
                )}
                <button
                  type="button"
                  className="btn-sm ghost"
                  onClick={() => void openSampleLightbox(selectedSample)}
                >
                  <ZoomIn size={13} /> 全屏灯箱
                </button>
              </div>
            </div>

            {/* High-res Evidence Preview */}
            <div
              style={{
                position: 'relative',
                width: '100%',
                height: 300,
                borderRadius: 10,
                overflow: 'hidden',
                background: 'var(--stage-bg)',
              }}
            >
              <EvidenceImg
                src={
                  sampleViewMode === 'annotated'
                    ? selectedSample.evidence?.annotated || selectedSample.evidence?.full
                    : selectedSample.evidence?.full || selectedSample.evidence?.annotated
                }
                alt={selectedSample.id}
                onClick={() => void openSampleLightbox(selectedSample)}
                style={{
                  width: '100%',
                  height: '100%',
                  objectFit: 'contain',
                  display: 'block',
                }}
              />
              <button
                type="button"
                className="btn-sm"
                onClick={() => void openSampleLightbox(selectedSample)}
                style={{
                  position: 'absolute',
                  right: 10,
                  bottom: 10,
                  background: 'rgba(12, 14, 22, 0.78)',
                  borderColor: 'rgba(255,255,255,0.2)',
                  color: '#fff',
                }}
              >
                <ZoomIn size={13} /> 点击放大
              </button>
            </div>

            {/* Full Metadata Card */}
            <div className="surface stack" style={{ padding: 14, gap: 10 }}>
              <strong style={{ fontSize: 13 }}>完整样本元数据</strong>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                  gap: 10,
                  fontSize: 12.5,
                }}
              >
                <div>
                  <span className="muted">视频点位</span>
                  <div>
                    {selectedSample.stream_name ||
                      (selectedSample.stream_id
                        ? streamNameMap.get(selectedSample.stream_id) ?? selectedSample.stream_id
                        : '—')}
                  </div>
                </div>
                <div>
                  <span className="muted">所属算法</span>
                  <div>
                    {selectedSample.algorithm_id
                      ? algoNameMap.get(selectedSample.algorithm_id) ?? selectedSample.algorithm_id
                      : '—'}
                  </div>
                </div>
                <div>
                  <span className="muted">修正目标类别</span>
                  <div>
                    {selectedSample.corrected_label
                      ? `${localizeLabel(selectedSample.corrected_label)} (${selectedSample.corrected_label})`
                      : '未修正（沿用原始检测）'}
                  </div>
                </div>
                <div>
                  <span className="muted">最高置信度</span>
                  <div>
                    {typeof selectedSample.score === 'number'
                      ? `${(selectedSample.score * 100).toFixed(1)}%`
                      : '—'}
                  </div>
                </div>
                <div>
                  <span className="muted">入库时间</span>
                  <div>{time(selectedSample.created)}</div>
                </div>
                <div>
                  <span className="muted">原始告警 ID</span>
                  <div className="row" style={{ gap: 4 }}>
                    <code className="muted-code" title={selectedSample.alert_id}>
                      {selectedSample.alert_id || '—'}
                    </code>
                    {selectedSample.alert_id && (
                      <CopyButton text={selectedSample.alert_id} label="" title="复制告警 ID" />
                    )}
                  </div>
                </div>
              </div>

              {(selectedSample.note || selectedSample.vlm_description || selectedSample.vlm_reason) && (
                <div
                  className="stack"
                  style={{
                    gap: 6,
                    paddingTop: 10,
                    borderTop: '1px solid var(--sep)',
                    fontSize: 12.5,
                  }}
                >
                  {selectedSample.note && (
                    <div>
                      <span className="muted">人工备注：</span>
                      <span>{selectedSample.note}</span>
                    </div>
                  )}
                  {selectedSample.vlm_description && (
                    <div>
                      <span className="muted">VLM 画面描述：</span>
                      <span>{selectedSample.vlm_description}</span>
                    </div>
                  )}
                  {selectedSample.vlm_reason && (
                    <div>
                      <span className="muted">VLM 研判理由：</span>
                      <span>{selectedSample.vlm_reason}</span>
                    </div>
                  )}
                </div>
              )}

              {(selectedSample.detections?.length ?? 0) > 0 && (
                <div style={{ paddingTop: 10, borderTop: '1px solid var(--sep)' }} className="stack">
                  <span className="muted" style={{ fontSize: 12 }}>
                    原始小模型检测目标 ({selectedSample.detections?.length})
                  </span>
                  <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                    {(selectedSample.detections ?? []).map((d, idx) => (
                      <Badge key={idx} tone="neutral">
                        {localizeLabel(d.label)} {((d.score ?? 0) * 100).toFixed(0)}%
                      </Badge>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className="row-between" style={{ gap: 8 }}>
              {selectedSample.alert_id ? (
                <button
                  type="button"
                  className="primary btn-sm"
                  onClick={() => {
                    const target = selectedSample.alert_id
                    setSelectedSample(null)
                    navigate(`#alerts/${encodeURIComponent(target)}`)
                  }}
                >
                  <ExternalLink size={14} /> 去告警中心查看原告警
                </button>
              ) : (
                <span />
              )}
              <button
                type="button"
                className="danger btn-sm"
                disabled={deletingSampleIds.has(selectedSample.id)}
                onClick={() => void removeSample(selectedSample)}
              >
                {deletingSampleIds.has(selectedSample.id) ? (
                  <LoaderCircle size={14} className="animate-spin" />
                ) : (
                  <Trash2 size={14} />
                )}
                删除此样本
              </button>
            </div>
          </div>
        </Drawer>
      )}

      {/* Fullscreen Image Lightbox */}
      {lightbox && (
        <ImageLightbox
          src={lightbox.src}
          alt={lightbox.alt}
          title={lightbox.title}
          altSrc={lightbox.altSrc}
          altLabel={lightbox.altLabel}
          origLabel={lightbox.origLabel}
          close={() => setLightbox(null)}
        />
      )}
    </div>
  )
}
