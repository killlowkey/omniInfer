import { useCallback, useEffect, useState } from 'react'
import {
  Brain,
  Database,
  Download,
  Plus,
  RefreshCw,
  Trash2,
} from 'lucide-react'
import {
  deleteFeedbackSample,
  deleteNegativeMemory,
  downloadFlywheelExport,
  listFeedbackSamples,
  listNegativeMemories,
  upsertNegativeMemory,
  type FeedbackSample,
  type NegativeMemory,
} from './api'
import { EvidenceImg } from './AlertsPanel'
import { Pagination } from './Pagination'
import { Badge, Empty, relativeTime, useConsole } from './ui'

export default function DataFlywheel() {
  const { data, notice, navigate } = useConsole()
  const [tab, setTab] = useState<'samples' | 'memories'>('samples')

  // Samples state
  const [samples, setSamples] = useState<FeedbackSample[]>([])
  const [sampleTotal, setSampleTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(12)
  const [verdictFilter, setVerdictFilter] = useState('')
  const [sourceFilter, setSourceFilter] = useState('')
  const [exporting, setExporting] = useState<string | null>(null)

  // Memories state
  const [memories, setMemories] = useState<NegativeMemory[]>([])
  const [newRule, setNewRule] = useState('')
  const [newStreamId, setNewStreamId] = useState('')
  const [newAlgoId, setNewAlgoId] = useState('')

  const loadAll = useCallback(async () => {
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
      setSamples(sRes.items)
      setSampleTotal(sRes.total)
      setMemories(mRes.items)
    } catch (e) {
      notice(e instanceof Error ? e.message : '加载数据飞轮失败', 'error')
    }
  }, [verdictFilter, sourceFilter, page, pageSize, notice])

  useEffect(() => {
    loadAll()
  }, [loadAll])

  const doExport = async (fmt: 'yolo' | 'coco' | 'vlm_jsonl') => {
    setExporting(fmt)
    try {
      await downloadFlywheelExport(fmt, verdictFilter || undefined)
      notice(`已导出 ${fmt.toUpperCase()} 训练数据包`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : '导出失败', 'error')
    } finally {
      setExporting(null)
    }
  }

  const addMemory = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newRule.trim()) return
    try {
      await upsertNegativeMemory({
        rule: newRule.trim(),
        stream_id: newStreamId || null,
        algorithm_id: newAlgoId || null,
        enabled: true,
      })
      setNewRule('')
      notice('防误报记忆已生效，将自动注入后续 VLM 复核 Prompt', 'success')
      loadAll()
    } catch (err) {
      notice(err instanceof Error ? err.message : '保存失败', 'error')
    }
  }

  const toggleMemory = async (m: NegativeMemory) => {
    try {
      await upsertNegativeMemory({
        id: m.id,
        rule: m.rule,
        stream_id: m.stream_id ?? null,
        algorithm_id: m.algorithm_id ?? null,
        enabled: !m.enabled,
      })
      loadAll()
    } catch (err) {
      notice(err instanceof Error ? err.message : '切换失败', 'error')
    }
  }

  const removeMemory = async (id: string) => {
    try {
      await deleteNegativeMemory(id)
      loadAll()
    } catch (err) {
      notice(err instanceof Error ? err.message : '删除失败', 'error')
    }
  }

  const removeSample = async (id: string) => {
    try {
      await deleteFeedbackSample(id)
      loadAll()
    } catch (err) {
      notice(err instanceof Error ? err.message : '删除失败', 'error')
    }
  }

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

        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="primary btn-sm"
            disabled={exporting !== null || sampleTotal === 0}
            onClick={() => doExport('yolo')}
          >
            <Download size={14} />
            {exporting === 'yolo' ? '打包中…' : '导出 YOLO ZIP'}
          </button>
          <button
            type="button"
            className="btn-sm"
            disabled={exporting !== null || sampleTotal === 0}
            onClick={() => doExport('coco')}
          >
            <Download size={14} />
            导出 COCO ZIP
          </button>
          <button
            type="button"
            className="btn-sm"
            disabled={exporting !== null || sampleTotal === 0}
            onClick={() => doExport('vlm_jsonl')}
          >
            <Download size={14} />
            导出 VLM SFT JSONL
          </button>
          <button type="button" className="ghost btn-sm" onClick={loadAll}>
            <RefreshCw size={14} />
          </button>
        </div>
      </div>

      {tab === 'samples' ? (
        <>
          <section className="surface row" style={{ gap: 8, flexWrap: 'wrap' }}>
            {(
              [
                ['', '', '全部样本'],
                ['false_positive', '', '误报负样本 (Hard Negatives)'],
                ['confirmed', '', '真警正样本'],
                ['', 'auto_hard_negative', 'VLM 自动挖掘'],
                ['', 'human_triage', '人工标注回流'],
              ] as const
            ).map(([v, s, lbl]) => (
              <button
                key={lbl}
                type="button"
                className={verdictFilter === v && sourceFilter === s ? 'primary btn-sm' : 'ghost btn-sm'}
                onClick={() => {
                  setVerdictFilter(v)
                  setSourceFilter(s)
                  setPage(1)
                }}
              >
                {lbl}
              </button>
            ))}
          </section>

          {samples.length === 0 ? (
            <section className="surface">
              <Empty
                title="暂无回流样本"
                description="在「告警复核中心」标记真警/误报，或当 VLM 自动拦截小模型高分误报时，困难样本会自动沉淀于此，并支持一键导出 YOLO / COCO / VLM SFT 数据集"
                action={
                  <button
                    type="button"
                    className="primary btn-sm"
                    onClick={() => navigate('#alerts')}
                  >
                    前往告警复核中心
                  </button>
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
                {samples.map((s) => (
                  <article key={s.id} className="surface" style={{ padding: 0, overflow: 'hidden' }}>
                    <EvidenceImg
                      src={s.evidence?.full || s.evidence?.annotated}
                      alt={s.id}
                      style={{ width: '100%', height: 150, objectFit: 'cover', display: 'block' }}
                    />
                    <div style={{ padding: 12 }} className="stack">
                      <div className="row-between">
                        <Badge tone={s.verdict === 'confirmed' ? 'danger' : 'success'}>
                          {s.verdict === 'confirmed' ? '正样本 (真警)' : '负样本 (误报)'}
                        </Badge>
                        <Badge tone="neutral">
                          {s.source === 'auto_hard_negative' ? 'VLM 自动挖掘' : '人工回流'}
                        </Badge>
                      </div>
                      <div style={{ fontSize: 13, fontWeight: 600 }}>
                        {s.stream_name || s.pipeline_id || s.alert_id}
                      </div>
                      <div className="muted" style={{ fontSize: 12 }}>
                        {s.corrected_label ? `修正类: ${s.corrected_label} · ` : ''}
                        {s.note || s.vlm_reason || s.vlm_description || '可用于微调小模型或 VLM'}
                      </div>
                      <div className="row-between">
                        <span className="muted" style={{ fontSize: 11 }}>{relativeTime(s.created)}</span>
                        <button
                          type="button"
                          className="ghost btn-sm"
                          onClick={() => removeSample(s.id)}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                  </article>
                ))}
              </div>

              <Pagination
                total={sampleTotal}
                page={page}
                pageSize={pageSize}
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
          <form onSubmit={addMemory} className="surface stack" style={{ gap: 10 }}>
            <div style={{ fontWeight: 600, fontSize: 14 }}>新增防误报提示记忆（免训练即时生效）</div>
            <div className="muted" style={{ fontSize: 12 }}>
              这里的规则会在对应视频流/算法调用 VLM 复核时自动注入 System Prompt，立即抑制重复场景误报。
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr 1fr auto', gap: 8, alignItems: 'end' }}>
              <label className="field">
                <span>排除规则描述</span>
                <input
                  value={newRule}
                  onChange={(e) => setNewRule(e.target.value)}
                  placeholder="例如：画面右下角广告牌上的人形图案不是真实入侵，应判为正常"
                  required
                />
              </label>
              <label className="field">
                <span>生效点位</span>
                <select value={newStreamId} onChange={(e) => setNewStreamId(e.target.value)}>
                  <option value="">全局生效</option>
                  {data.streams.map((s) => (
                    <option key={s.id} value={s.id}>{s.name}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>生效算法</span>
                <select value={newAlgoId} onChange={(e) => setNewAlgoId(e.target.value)}>
                  <option value="">全部算法</option>
                  {data.algorithms.map((a) => (
                    <option key={a.id} value={a.id}>{a.name}</option>
                  ))}
                </select>
              </label>
              <button type="submit" className="primary btn-sm">
                <Plus size={14} /> 添加规则
              </button>
            </div>
          </form>

          {memories.length === 0 ? (
            <section className="surface">
              <Empty
                title="暂无防误报提示记忆"
                description="可在上方手动添加，或在「告警复核中心」标记误报时自动生成"
              />
            </section>
          ) : (
            <section className="surface stack" style={{ gap: 8 }}>
              {memories.map((m) => (
                <div
                  key={m.id}
                  className="row-between"
                  style={{
                    padding: '10px 12px',
                    borderRadius: 8,
                    border: '1px solid var(--line)',
                    opacity: m.enabled ? 1 : 0.55,
                    gap: 12,
                  }}
                >
                  <div className="stack" style={{ gap: 4 }}>
                    <div style={{ fontSize: 13.5, fontWeight: 500 }}>{m.rule}</div>
                    <div className="row" style={{ gap: 6 }}>
                      <Badge tone={m.enabled ? 'success' : 'neutral'}>
                        {m.enabled ? '生效中' : '已停用'}
                      </Badge>
                      <span className="muted" style={{ fontSize: 12 }}>
                        点位：{m.stream_name || m.stream_id || '全局'} · 算法：{m.algorithm_id || '全部'} · {relativeTime(m.created)}
                      </span>
                    </div>
                  </div>
                  <div className="row" style={{ gap: 6 }}>
                    <button type="button" className="ghost btn-sm" onClick={() => toggleMemory(m)}>
                      {m.enabled ? '停用' : '启用'}
                    </button>
                    <button type="button" className="ghost btn-sm" onClick={() => removeMemory(m.id)}>
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>
              ))}
            </section>
          )}
        </div>
      )}
    </div>
  )
}
