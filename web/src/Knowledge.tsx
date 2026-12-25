import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import {
  AlertCircle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  FilePlus,
  FileText,
  LoaderCircle,
  MoreHorizontal,
  Plus,
  Search,
  Sparkles,
  Square,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import {
  deleteKbDocument,
  listKbDocuments,
  remove,
  request,
  save,
  type Base,
  type Chunk,
  type KbDocument,
} from './api'
import {
  Badge,
  CopyButton,
  DropdownMenu,
  Empty,
  Form,
  formatRelevance,
  HighlightText,
  identity,
  Identity,
  MarkdownView,
  Modal,
  NumberInput,
  Options,
  PageHeader,
  SearchInput,
  str,
  useConsole,
} from './ui'
import { Pagination, usePagination } from './Pagination'

const QUICK_PROMPTS = [
  { label: '人员入侵处置', query: '人员入侵后应如何处置？' },
  { label: '烟火应急步骤', query: '发现烟火时的现场应急步骤是什么？' },
  { label: '缺陷分级隔离', query: '工业质检发现缺陷怎么分级与隔离？' },
]

const CHUNK_PRESETS = [
  { label: '短问答', size: 300, overlap: 32 },
  { label: '标准文档', size: 512, overlap: 48 },
  { label: '长手册', size: 1024, overlap: 128 },
]

const ALLOWED_TEXT_EXTS = ['.txt', '.md', '.json', '.csv']
const MAX_TEXT_FILE_MB = 5
const CHUNK_COLLAPSE_LEN = 260

function isAllowedTextFile(file: File): boolean {
  const lower = file.name.toLowerCase()
  return ALLOWED_TEXT_EXTS.some((ext) => lower.endsWith(ext))
}

function ChunkCard({
  chunk,
  highlightQuery,
}: {
  chunk: Chunk
  highlightQuery?: string
}) {
  const [expanded, setExpanded] = useState(false)
  const rel = formatRelevance(chunk.score)
  const isLong = chunk.content.length > CHUNK_COLLAPSE_LEN
  const displayContent =
    isLong && !expanded ? chunk.content.slice(0, CHUNK_COLLAPSE_LEN) + '…' : chunk.content

  return (
    <article className="chunk-card">
      <div className="row-between">
        <div className="row" style={{ gap: 6, minWidth: 0 }}>
          <FileText style={{ color: 'var(--muted)' }} />
          <strong style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
            <HighlightText text={chunk.title} query={highlightQuery} />
          </strong>
          <Badge tone="neutral">#{chunk.index + 1}</Badge>
        </div>
        {rel && (
          <Badge
            tone="info"
            title={`混合检索综合相关度 ${rel.pct}（结合关键词与语义召回，原始分 ${rel.raw}，越高越相关）`}
          >
            相关度 {rel.pct}
          </Badge>
        )}
      </div>
      <p style={{ whiteSpace: 'pre-wrap' }}>
        <HighlightText text={displayContent} query={highlightQuery} />
      </p>
      {isLong && (
        <div style={{ marginTop: 4 }}>
          <button
            type="button"
            className="ghost btn-sm"
            style={{ padding: '2px 6px', minHeight: 24, fontSize: 12 }}
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? <ChevronUp /> : <ChevronDown />}
            {expanded ? '收起' : `展开全文（共 ${chunk.content.length} 字）`}
          </button>
        </div>
      )}
    </article>
  )
}

function ChunkList({
  items,
  emptyText,
  highlightQuery,
}: {
  items: Chunk[]
  emptyText: string
  highlightQuery?: string
}) {
  if (!items.length) return <Empty title={emptyText} />
  return (
    <div>
      {items.map((c) => (
        <ChunkCard key={`${c.id}-${c.index}`} chunk={c} highlightQuery={highlightQuery} />
      ))}
    </div>
  )
}

function ImportDocumentModal({
  base,
  onClose,
  onImported,
}: {
  base: Base
  onClose: () => void
  onImported: () => void
}) {
  const { notice } = useConsole()
  const [importTab, setImportTab] = useState<'file' | 'text'>('file')
  const [files, setFiles] = useState<File[]>([])
  const [dragging, setDragging] = useState(false)
  const [title, setTitle] = useState('')
  const [pasteContent, setPasteContent] = useState('')
  const [chunkSize, setChunkSize] = useState(512)
  const [overlap, setOverlap] = useState(48)
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [progress, setProgress] = useState<{ current: number; total: number; name: string } | null>(
    null,
  )
  const fileInputRef = useRef<HTMLInputElement>(null)

  const overlapInvalid = overlap >= chunkSize

  const addFiles = useCallback(
    (incoming: FileList | File[]) => {
      const list = Array.from(incoming)
      if (!list.length) return
      const rejected: string[] = []
      const accepted: File[] = []
      for (const f of list) {
        if (!isAllowedTextFile(f)) {
          rejected.push(`${f.name}（格式不支持）`)
          continue
        }
        if (f.size === 0) {
          rejected.push(`${f.name}（空文件）`)
          continue
        }
        if (f.size > MAX_TEXT_FILE_MB * 1024 * 1024) {
          rejected.push(`${f.name}（超过 ${MAX_TEXT_FILE_MB} MB）`)
          continue
        }
        accepted.push(f)
      }
      if (rejected.length) {
        notice(`已跳过：${rejected.slice(0, 3).join('、')}`, 'error')
      }
      if (!accepted.length) return

      setFiles((prev) => {
        const merged = [...prev]
        for (const f of accepted) {
          if (!merged.some((x) => x.name === f.name && x.size === f.size)) {
            merged.push(f)
          }
        }
        if (merged.length === 1 && !title.trim()) {
          setTitle(merged[0].name.replace(/\.[^.]+$/, ''))
        }
        return merged
      })
      setError('')
    },
    [notice, title],
  )

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragging(false)
    if (e.dataTransfer.files?.length) addFiles(e.dataTransfer.files)
  }

  const removeFileAt = (idx: number) => {
    setFiles((prev) => {
      const next = prev.filter((_, i) => i !== idx)
      if (next.length === 1) {
        setTitle(next[0].name.replace(/\.[^.]+$/, ''))
      } else if (next.length === 0) {
        setTitle('')
      }
      return next
    })
  }

  async function handleSubmit() {
    if (submitting) return
    setError('')

    if (chunkSize < 64) {
      setError('分片大小不能小于 64 字符')
      return
    }
    if (overlap < 0) {
      setError('重叠字符数不能小于 0')
      return
    }
    if (overlapInvalid) {
      setError(`重叠字符数（${overlap}）必须小于分片大小（${chunkSize}）`)
      return
    }

    const endpoint = `knowledge-bases/${base.id}/documents`

    if (importTab === 'file') {
      if (!files.length) {
        setError('请先选择或拖入至少一个文本文件')
        return
      }
      setSubmitting(true)
      let totalChunks = 0
      let succeeded = 0
      const failedNames: string[] = []
      try {
        for (let i = 0; i < files.length; i++) {
          const f = files[i]
          setProgress({ current: i + 1, total: files.length, name: f.name })
          try {
            const content = await f.text()
            if (!content.trim()) {
              failedNames.push(`${f.name}（内容为空）`)
              continue
            }
            const docTitle =
              files.length === 1 && title.trim() ? title.trim() : f.name
            const res = await request<{ chunks: number }>(endpoint, {
              title: docTitle,
              content,
              chunk_size: chunkSize,
              overlap,
            })
            totalChunks += res.chunks
            succeeded += 1
          } catch (e) {
            failedNames.push(
              `${f.name}（${e instanceof Error ? e.message : '导入失败'}）`,
            )
          }
        }
        if (succeeded > 0) {
          notice(
            failedNames.length
              ? `已导入 ${succeeded}/${files.length} 个文件（共 ${totalChunks} 片段），失败 ${failedNames.length} 个`
              : `已导入 ${succeeded} 个文件，共切分 ${totalChunks} 个片段`,
            failedNames.length ? 'info' : 'success',
          )
          onImported()
          if (!failedNames.length) {
            onClose()
            return
          }
        }
        if (failedNames.length) {
          setError(`以下文件导入失败：${failedNames.join('；')}`)
        }
      } finally {
        setSubmitting(false)
        setProgress(null)
      }
      return
    }

    // Paste text tab
    if (!pasteContent.trim()) {
      setError('请输入或粘贴文档正文内容')
      return
    }
    setSubmitting(true)
    try {
      const r = await request<{ chunks: number }>(endpoint, {
        title: title.trim() || '文本记录',
        content: pasteContent,
        chunk_size: chunkSize,
        overlap,
      })
      notice(`已导入「${title.trim() || '文本记录'}」，共 ${r.chunks} 个片段`, 'success')
      onImported()
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Modal
      title={`导入文档 · ${base.name}`}
      close={() => !submitting && onClose()}
      footer={
        <div className="form-actions" style={{ marginTop: 0 }}>
          <button type="button" disabled={submitting} onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="primary"
            disabled={submitting || overlapInvalid}
            onClick={() => void handleSubmit()}
          >
            {submitting && <LoaderCircle className="animate-spin" />}
            {submitting
              ? progress
                ? `导入中 (${progress.current}/${progress.total})…`
                : '导入中…'
              : importTab === 'file' && files.length > 1
                ? `批量导入 (${files.length} 个文件)`
                : '导入文档'}
          </button>
        </div>
      }
    >
      <div className="form-stack">
        <div className="tabs" role="tablist" style={{ alignSelf: 'flex-start' }}>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={importTab === 'file'}
            disabled={submitting}
            onClick={() => {
              setImportTab('file')
              setError('')
            }}
          >
            <Upload />
            上传文件
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={importTab === 'text'}
            disabled={submitting}
            onClick={() => {
              setImportTab('text')
              setError('')
            }}
          >
            <FileText />
            粘贴文本
          </button>
        </div>

        {importTab === 'file' ? (
          <div className="stack-sm">
            <div
              className={`dropzone-box ${dragging ? 'dragging' : ''}`}
              onDragOver={(e) => {
                e.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              onClick={() => !submitting && fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if ((e.key === 'Enter' || e.key === ' ') && !submitting) {
                  e.preventDefault()
                  fileInputRef.current?.click()
                }
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".txt,.md,.json,.csv"
                style={{ display: 'none' }}
                onChange={(e) => {
                  if (e.target.files?.length) addFiles(e.target.files)
                  e.target.value = ''
                }}
              />
              <div className="upload-placeholder">
                <Upload style={{ color: 'var(--accent)' }} />
                <div>
                  <strong style={{ fontSize: 13 }}>
                    点击或拖入纯文本文件（支持多选批量导入）
                  </strong>
                  <small>
                    仅支持 .txt / .md / .json / .csv 格式，单文件不超过 {MAX_TEXT_FILE_MB} MB
                  </small>
                </div>
              </div>
            </div>

            {files.length > 0 && (
              <div className="stack-sm">
                <div className="row-between">
                  <small>已选 {files.length} 个文件</small>
                  {files.length > 1 && (
                    <button
                      type="button"
                      className="ghost btn-sm"
                      disabled={submitting}
                      onClick={() => {
                        setFiles([])
                        setTitle('')
                      }}
                    >
                      清空已选
                    </button>
                  )}
                </div>
                <div
                  className="stack-sm"
                  style={{ maxHeight: 160, overflowY: 'auto', gap: 6 }}
                >
                  {files.map((f, idx) => (
                    <div
                      key={`${f.name}-${f.size}-${idx}`}
                      className="row-between"
                      style={{
                        padding: '6px 10px',
                        borderRadius: 8,
                        background: 'var(--surface-2)',
                        border: '1px solid var(--sep)',
                      }}
                    >
                      <div className="row" style={{ gap: 6, minWidth: 0 }}>
                        <FileText style={{ color: 'var(--muted)' }} />
                        <span
                          style={{
                            fontSize: 12.5,
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {f.name}
                        </span>
                        <small>{(f.size / 1024).toFixed(1)} KB</small>
                      </div>
                      <button
                        type="button"
                        className="icon-btn btn-sm"
                        disabled={submitting}
                        aria-label={`移除 ${f.name}`}
                        onClick={() => removeFileAt(idx)}
                      >
                        <X />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {files.length === 1 && (
              <label>
                <span>文档标题（已按文件名预填，可修改）</span>
                <input
                  value={title}
                  disabled={submitting}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="留空则使用文件名"
                />
              </label>
            )}

            {progress && (
              <div className="upload-progress">
                <div className="row-between" style={{ fontSize: 12 }}>
                  <span>
                    正在导入 {progress.current}/{progress.total}：{progress.name}
                  </span>
                  <span className="mono">
                    {Math.round((progress.current / progress.total) * 100)}%
                  </span>
                </div>
                <div className="upload-progress-track">
                  <div
                    className="upload-progress-fill"
                    style={{ width: `${(progress.current / progress.total) * 100}%` }}
                  />
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="stack-sm">
            <label>
              <span>文档标题</span>
              <input
                value={title}
                disabled={submitting}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="例如：厂区消防应急预案（留空默认「文本记录」）"
              />
            </label>
            <label>
              <span className="row-between">
                <span>正文内容</span>
                <small>{pasteContent.length} 字符</small>
              </span>
              <textarea
                rows={6}
                value={pasteContent}
                disabled={submitting}
                onChange={(e) => setPasteContent(e.target.value)}
                placeholder="直接粘贴规范条款、SOP 操作手册或问答条目…"
              />
            </label>
          </div>
        )}

        <div
          className="stack-sm"
          style={{
            padding: '12px 14px',
            borderRadius: 10,
            background: 'var(--surface-2)',
            border: '1px solid var(--sep)',
          }}
        >
          <div className="row-between" style={{ flexWrap: 'wrap', gap: 6 }}>
            <strong style={{ fontSize: 12.5 }}>分片切分参数</strong>
            <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
              {CHUNK_PRESETS.map((p) => {
                const active = chunkSize === p.size && overlap === p.overlap
                return (
                  <button
                    key={p.label}
                    type="button"
                    className={`btn-sm ${active ? 'primary' : ''}`}
                    style={{ minHeight: 24, padding: '2px 8px', fontSize: 11.5 }}
                    disabled={submitting}
                    onClick={() => {
                      setChunkSize(p.size)
                      setOverlap(p.overlap)
                    }}
                  >
                    {p.label} ({p.size}/{p.overlap})
                  </button>
                )
              })}
            </div>
          </div>

          <div className="pair">
            <label>
              <span>分片大小（字符）</span>
              <NumberInput
                value={chunkSize}
                onChange={setChunkSize}
                min={64}
                max={8192}
                step={64}
                integer
                fallback={512}
                disabled={submitting}
              />
            </label>
            <label>
              <span>相邻重叠（字符）</span>
              <NumberInput
                value={overlap}
                onChange={setOverlap}
                min={0}
                max={Math.max(0, chunkSize - 1)}
                step={16}
                integer
                fallback={48}
                disabled={submitting}
              />
            </label>
          </div>

          {overlapInvalid && (
            <small style={{ color: 'var(--danger)' }}>
              重叠字符数（{overlap}）必须小于分片大小（{chunkSize}），否则无法向前推进切分。
            </small>
          )}
        </div>

        {error && (
          <div className="inline-alert" role="alert">
            <AlertCircle />
            <span>{error}</span>
          </div>
        )}
      </div>
    </Modal>
  )
}

function Documents({
  base,
  onStatsChange,
}: {
  base: Base
  onStatsChange: (stats: { docsCount: number; chunksCount: number }) => void
}) {
  const { data, notice, navigate, confirm } = useConsole()
  const path = 'knowledge-bases/' + base.id + '/'
  const [docs, setDocs] = useState<KbDocument[]>([])
  const [items, setItems] = useState<Chunk[]>()
  const [selectedDoc, setSelectedDoc] = useState<string>('all')
  const [error, setError] = useState('')
  const [adding, setAdding] = useState(false)
  const [mode, setMode] = useState<'search' | 'ask'>('ask')
  const [queryText, setQueryText] = useState('')
  const [topK, setTopK] = useState(3)
  const [chunkFilter, setChunkFilter] = useState('')
  const [answer, setAnswer] = useState<{ answer?: string; citations: Chunk[] }>()
  const [queryBusy, setQueryBusy] = useState(false)
  const [queryError, setQueryError] = useState('')
  const [version, update] = useState(0)

  const chunksCardRef = useRef<HTMLElement>(null)
  const queryAbortRef = useRef<AbortController | null>(null)

  const chatModels = useMemo(
    () => data.models.filter((m) => !m.disabled && (!m.type || ['llm', 'vlm'].includes(m.type))),
    [data.models],
  )
  const [selectedModel, setSelectedModel] = useState(chatModels[0]?.id ?? '')

  useEffect(() => {
    if (chatModels.length && !chatModels.some((m) => m.id === selectedModel)) {
      setSelectedModel(chatModels[0].id)
    } else if (!chatModels.length && selectedModel) {
      setSelectedModel('')
    }
  }, [chatModels, selectedModel])

  useEffect(() => () => queryAbortRef.current?.abort(), [])

  useEffect(() => {
    const abort = new AbortController()
    setError('')
    Promise.all([
      listKbDocuments(base.id, abort.signal),
      request<Chunk[]>(path + 'chunks', undefined, abort.signal),
    ])
      .then(([docList, chunkList]) => {
        setDocs(docList)
        setItems(chunkList)
        onStatsChange({ docsCount: docList.length, chunksCount: chunkList.length })
        if (selectedDoc !== 'all' && !docList.some((d) => d.id === selectedDoc)) {
          setSelectedDoc('all')
        }
      })
      .catch((e) => {
        if (!abort.signal.aborted) setError(e instanceof Error ? e.message : String(e))
      })
    return () => abort.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base.id, path, version])

  const filteredChunks = useMemo(() => {
    if (!items) return []
    return items.filter((c) => {
      if (selectedDoc !== 'all' && c.document !== selectedDoc) return false
      if (!chunkFilter.trim()) return true
      const q = chunkFilter.toLowerCase()
      return c.title.toLowerCase().includes(q) || c.content.toLowerCase().includes(q)
    })
  }, [items, selectedDoc, chunkFilter])

  const pagedChunks = usePagination(filteredChunks, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
    resetDeps: [base.id, selectedDoc, chunkFilter],
  })

  async function handleRemoveDoc(doc: KbDocument) {
    const ok = await confirm({
      title: '确认删除文档',
      message: `确定要从知识库「${base.name}」中删除文档「${doc.title}」吗？此操作不可恢复。`,
      impacts: [`将同步移除该文档切分出的 ${doc.chunks} 个知识片段（共 ${doc.chars} 字）`],
      confirmText: '确认删除',
      tone: 'danger',
    })
    if (!ok) return
    try {
      const res = await deleteKbDocument(base.id, doc.id)
      notice(`已删除「${doc.title}」（${res.removed_chunks} 片段）`, 'success')
      if (selectedDoc === doc.id) setSelectedDoc('all')
      update((v) => v + 1)
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    }
  }

  async function handleQuerySubmit(e?: React.FormEvent) {
    e?.preventDefault()
    if (queryBusy) {
      queryAbortRef.current?.abort()
      return
    }
    const q = queryText.trim()
    if (!q) {
      setQueryError('请输入要查询的问题或关键词')
      return
    }
    if (mode === 'ask' && !selectedModel) {
      setQueryError('当前没有可用的对话模型，请先添加模型或切换至「检索」模式')
      return
    }

    const ctrl = new AbortController()
    queryAbortRef.current = ctrl
    setQueryBusy(true)
    setQueryError('')
    setAnswer(undefined)
    try {
      const body = {
        query: q,
        top_k: Math.min(50, Math.max(1, Math.round(topK || 3))),
        model: mode === 'ask' ? selectedModel || undefined : undefined,
      }
      const res =
        mode === 'search'
          ? { citations: await request<Chunk[]>(path + mode, body, ctrl.signal) }
          : await request<{ answer: string; citations: Chunk[] }>(path + mode, body, ctrl.signal)
      if (!ctrl.signal.aborted) {
        setAnswer(res)
      }
    } catch (err) {
      if (ctrl.signal.aborted) {
        notice('已取消本次请求', 'info')
      } else {
        setQueryError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (queryAbortRef.current === ctrl) {
        queryAbortRef.current = null
        setQueryBusy(false)
      }
    }
  }

  return (
    <div className="kb-grid">
      <div className="stack">
        <section className="surface surface-tight">
          <div className="surface-head">
            <div className="row">
              <h2>文档 ({docs.length})</h2>
              {base.embedding_model && <Badge tone="neutral">{base.embedding_model}</Badge>}
            </div>
            <button type="button" className="primary btn-sm" onClick={() => setAdding(true)}>
              <FilePlus />
              导入文档
            </button>
          </div>

          {docs.length > 0 ? (
            <div>
              <button
                type="button"
                className={`doc-item ${selectedDoc === 'all' ? 'active' : ''}`}
                style={{ width: '100%', borderRadius: 0, borderLeft: 0, borderRight: 0, borderTop: 0 }}
                onClick={() => setSelectedDoc('all')}
              >
                <strong>全部文档</strong>
                <Badge tone="neutral">{items?.length ?? 0} 片段</Badge>
              </button>
              {docs.map((doc) => (
                <div
                  key={doc.id}
                  className={`doc-item ${selectedDoc === doc.id ? 'active' : ''}`}
                  style={{ padding: 0 }}
                >
                  <button
                    type="button"
                    className="ghost"
                    style={{
                      flex: 1,
                      minWidth: 0,
                      justifyContent: 'flex-start',
                      textAlign: 'left',
                      padding: '10px 12px',
                      borderRadius: 0,
                    }}
                    onClick={() => setSelectedDoc(doc.id)}
                  >
                    <div className="row" style={{ gap: 6, minWidth: 0, flexWrap: 'wrap' }}>
                      <strong
                        style={{
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {doc.title}
                      </strong>
                      <Badge tone="neutral">{doc.chunks} 片段</Badge>
                      <small>{doc.chars} 字</small>
                    </div>
                  </button>
                  <button
                    type="button"
                    className="icon-btn danger-ghost btn-sm"
                    style={{ marginRight: 8 }}
                    title="删除文档"
                    aria-label={`删除 ${doc.title}`}
                    onClick={() => void handleRemoveDoc(doc)}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <Empty
              title="暂无文档"
              description="导入 .txt / .md / .json / .csv 文件或直接粘贴文本，系统将自动切分并建立索引"
              action={
                <button type="button" className="primary btn-sm" onClick={() => setAdding(true)}>
                  <FilePlus /> 导入文档
                </button>
              }
            />
          )}
        </section>

        <section ref={chunksCardRef} className="surface surface-tight">
          <div className="toolbar" style={{ flexWrap: 'wrap', gap: 8 }}>
            <strong style={{ fontSize: 13 }}>
              {selectedDoc === 'all'
                ? `片段 (${filteredChunks.length})`
                : `${docs.find((d) => d.id === selectedDoc)?.title ?? ''} (${filteredChunks.length})`}
            </strong>
            <SearchInput
              value={chunkFilter}
              onChange={setChunkFilter}
              placeholder="筛选片段标题或正文…"
              ariaLabel="筛选片段"
            />
          </div>

          {error && (
            <div className="surface-body">
              <div className="inline-alert" role="alert">
                <AlertCircle />
                <span>{error}</span>
              </div>
            </div>
          )}

          {items ? (
            <ChunkList
              items={pagedChunks.pageItems}
              emptyText={chunkFilter ? '无匹配片段' : '暂无片段'}
              highlightQuery={chunkFilter}
            />
          ) : (
            <Empty title="加载中…" />
          )}

          {pagedChunks.total > 0 && (
            <div style={{ padding: '0 12px 12px' }}>
              <Pagination
                compact
                scrollTargetRef={chunksCardRef}
                page={pagedChunks.page}
                pageSize={pagedChunks.pageSize}
                total={pagedChunks.total}
                onPageChange={pagedChunks.setPage}
                onPageSizeChange={pagedChunks.setPageSize}
                pageSizeOptions={pagedChunks.pageSizeOptions}
                unit="条"
                label="知识片段"
              />
            </div>
          )}
        </section>
      </div>

      <section className="surface stack">
        <div className="row-between">
          <h2>检索问答</h2>
          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={mode === 'ask'}
              onClick={() => {
                setQueryError('')
                setAnswer(undefined)
                setMode('ask')
              }}
            >
              <Sparkles />
              问答
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={mode === 'search'}
              onClick={() => {
                setQueryError('')
                setAnswer(undefined)
                setMode('search')
              }}
            >
              <Search />
              检索
            </button>
          </div>
        </div>

        {base.id === 'sop' && (
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            {QUICK_PROMPTS.map((q) => (
              <button
                key={q.label}
                type="button"
                className="btn-sm"
                onClick={() => setQueryText(q.query)}
              >
                {q.label}
              </button>
            ))}
          </div>
        )}

        {mode === 'ask' && chatModels.length === 0 && (
          <div className="inline-alert" role="status">
            <AlertCircle />
            <span className="grow">
              当前没有已启用的对话模型，无法生成回答（可先切至「检索」模式查看命中片段）。
            </span>
            <button
              type="button"
              className="btn-sm"
              onClick={() => navigate('#models')}
            >
              前往模型广场 <ArrowRight />
            </button>
          </div>
        )}

        <form className="form-stack" onSubmit={(e) => void handleQuerySubmit(e)}>
          <label>
            <span>{mode === 'ask' ? '提问内容' : '检索关键词 / 语句'}</span>
            <textarea
              value={queryText}
              onChange={(e) => {
                setQueryText(e.target.value)
                if (queryError) setQueryError('')
              }}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                  e.preventDefault()
                  void handleQuerySubmit()
                }
              }}
              rows={3}
              placeholder={
                base.id === 'sop'
                  ? '例如：人员入侵后应如何处置？（Ctrl+Enter 快速提交）'
                  : '输入要在当前知识库中查询的问题或关键词…（Ctrl+Enter 快速提交）'
              }
            />
          </label>

          <div className={mode === 'ask' ? 'pair' : ''}>
            <label>
              <span>召回片段数（Top-K）</span>
              <NumberInput
                value={topK}
                onChange={setTopK}
                min={1}
                max={50}
                integer
                fallback={3}
              />
            </label>
            {mode === 'ask' && (
              <label>
                <span>问答模型</span>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  disabled={chatModels.length === 0}
                >
                  {chatModels.length === 0 ? (
                    <option value="">暂无可用对话模型</option>
                  ) : (
                    <Options items={chatModels} />
                  )}
                </select>
              </label>
            )}
          </div>

          {queryError && (
            <div className="inline-alert" role="alert">
              <AlertCircle />
              <span>{queryError}</span>
            </div>
          )}

          <div className="form-actions">
            {queryBusy ? (
              <button
                type="button"
                className="danger"
                onClick={() => queryAbortRef.current?.abort()}
              >
                <Square /> 取消请求
              </button>
            ) : (
              <button
                type="submit"
                className="primary"
                disabled={!queryText.trim() || (mode === 'ask' && chatModels.length === 0)}
              >
                {mode === 'search' ? <Search /> : <Sparkles />}
                {mode === 'search' ? '检索片段' : '开始提问'}
              </button>
            )}
          </div>
        </form>

        {queryBusy && (
          <div className="result-panel">
            <div className="result-block stack-sm">
              <div className="row" style={{ gap: 8, color: 'var(--accent)', fontSize: 12.5 }}>
                <LoaderCircle className="animate-spin" />
                <span>{mode === 'ask' ? '正在检索片段并生成回答…' : '正在检索相关片段…'}</span>
              </div>
              <div className="skeleton-box" style={{ height: 16, width: '92%' }} />
              <div className="skeleton-box" style={{ height: 16, width: '80%' }} />
              <div className="skeleton-box" style={{ height: 16, width: '64%' }} />
            </div>
          </div>
        )}

        {answer && !queryBusy && (
          <div className="result-panel">
            {answer.answer && (
              <div className="result-block result-answer">
                <div className="result-block-head">
                  <strong>回答</strong>
                  <CopyButton text={answer.answer} />
                </div>
                <MarkdownView text={answer.answer} />
              </div>
            )}
            <div className="surface surface-tight">
              <div className="surface-head">
                <h3>引用片段 ({answer.citations.length})</h3>
              </div>
              <ChunkList items={answer.citations} emptyText="无匹配片段" />
            </div>
          </div>
        )}
      </section>

      {adding && (
        <ImportDocumentModal
          base={base}
          onClose={() => setAdding(false)}
          onImported={() => {
            setError('')
            update((v) => v + 1)
          }}
        />
      )}
    </div>
  )
}

export default function Knowledge() {
  const { data, refresh, notice, confirm } = useConsole()
  const bases = data['knowledge-bases']
  const [selectedId, setSelectedId] = useState('sop')
  const [createOpen, setCreateOpen] = useState(false)
  const [kbStats, setKbStats] = useState<{ docsCount: number; chunksCount: number }>({
    docsCount: 0,
    chunksCount: 0,
  })
  const base = bases.find((b) => b.id === selectedId) ?? bases[0]

  const handleStatsChange = useCallback(
    (stats: { docsCount: number; chunksCount: number }) => {
      setKbStats(stats)
    },
    [],
  )

  const handleDeleteCurrentKb = useCallback(async () => {
    if (!base) return
    const refPipelines = data.pipelines.filter((p) =>
      p.nodes.some((n) => n.type === 'kb_retrieve' && n.kb_id === base.id),
    )
    const impacts = [
      `包含 ${kbStats.docsCount} 篇文档、共 ${kbStats.chunksCount} 个知识片段，删除后全部清空`,
      ...(refPipelines.length > 0
        ? [
            `有 ${refPipelines.length} 个编排流程正在引用该知识库：${refPipelines
              .slice(0, 3)
              .map((p) => p.name)
              .join('、')}`,
          ]
        : []),
    ]
    const ok = await confirm({
      title: '确认删除知识库',
      message: `确定要永久删除知识库「${base.name}」（${base.id}）吗？此操作无法撤销。`,
      impacts,
      confirmText: '确认删除知识库',
      tone: 'danger',
    })
    if (!ok) return
    try {
      await remove('knowledge-bases', base.id)
      refresh()
      notice(`已删除知识库「${base.name}」`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    }
  }, [base, confirm, data.pipelines, kbStats.chunksCount, kbStats.docsCount, notice, refresh])

  return (
    <div className="stack">
      <PageHeader
        title="知识库"
        description="管理业务 SOP 与行业文档切片，提供混合检索与 RAG 问答能力"
        secondaryActions={
          base ? (
            <DropdownMenu
              ariaLabel="管理当前知识库"
              trigger={
                <>
                  <MoreHorizontal />
                  <span>管理当前知识库</span>
                </>
              }
              items={[
                {
                  label: `删除当前知识库（${base.name}）`,
                  icon: <Trash2 />,
                  danger: true,
                  onClick: () => void handleDeleteCurrentKb(),
                },
              ]}
            />
          ) : undefined
        }
        primaryAction={
          <button type="button" className="primary btn-sm" onClick={() => setCreateOpen(true)}>
            <Plus />
            新建知识库
          </button>
        }
        tabs={
          bases.length > 0 ? (
            <div className="kb-strip">
              {bases.map((b) => (
                <button
                  key={b.id}
                  type="button"
                  className={`kb-pill ${b.id === base?.id ? 'active' : ''}`}
                  onClick={() => {
                    setSelectedId(b.id)
                    setKbStats({ docsCount: 0, chunksCount: 0 })
                  }}
                >
                  {b.name}
                </button>
              ))}
            </div>
          ) : undefined
        }
      />

      {base ? (
        <Documents key={base.id} base={base} onStatsChange={handleStatsChange} />
      ) : (
        <section className="surface">
          <Empty
            title="暂无知识库"
            description="新建知识库并导入业务 SOP、应急预案或运维手册，即可在流程编排和检索问答中引用"
            action={
              <button type="button" className="primary btn-sm" onClick={() => setCreateOpen(true)}>
                <Plus />
                新建知识库
              </button>
            }
          />
        </section>
      )}

      {createOpen && (
        <Modal title="新建知识库" close={() => setCreateOpen(false)}>
          <Form
            label="创建"
            cancel={() => setCreateOpen(false)}
            submit={async (f) => {
              const b = await save('knowledge-bases', {
                ...identity(f, bases),
                embedding_model: str(f, 'model') || undefined,
              })
              setSelectedId(b.id)
              refresh()
              setCreateOpen(false)
              notice(`已创建「${b.name}」`, 'success')
            }}
          >
            <Identity idPlaceholder="factory-sop" />
            <label>
              <span>向量模型</span>
              <select name="model">
                <option value="">本地混合检索（零额外算力/费用）</option>
                <Options
                  items={data.models.filter(
                    (m) => !m.disabled && (m.type === 'embedding' || m.engine === 'mock'),
                  )}
                />
              </select>
              <small style={{ marginTop: 4 }}>
                决定文档如何被理解与召回：默认「本地混合检索」开箱即用，擅长专有名词与规则条款精准匹配；若已部署专用 Embedding 向量模型，选择它可提升长段语义理解与近义词召回能力。
              </small>
            </label>
          </Form>
        </Modal>
      )}
    </div>
  )
}
