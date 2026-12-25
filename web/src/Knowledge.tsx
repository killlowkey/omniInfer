import { useEffect, useMemo, useState } from 'react'
import { FilePlus, FileText, Plus, Search, Sparkles, Trash2 } from 'lucide-react'
import {
  deleteKbDocument,
  listKbDocuments,
  request,
  save,
  type Base,
  type Chunk,
  type KbDocument,
} from './api'
import {
  Badge,
  CopyButton,
  Delete,
  Empty,
  Form,
  formatRelevance,
  identity,
  Identity,
  Modal,
  Options,
  str,
  useConsole,
} from './ui'
import { Pagination, usePagination } from './Pagination'

const QUICK_PROMPTS = [
  { label: '人员入侵处置', query: '人员入侵后应如何处置？' },
  { label: '烟火应急步骤', query: '发现烟火时的现场应急步骤是什么？' },
  { label: '缺陷分级隔离', query: '工业质检发现缺陷怎么分级与隔离？' },
]

function ChunkList({ items, emptyText }: { items: Chunk[]; emptyText: string }) {
  if (!items.length) return <Empty title={emptyText} />
  return (
    <div>
      {items.map((c) => {
        const rel = formatRelevance(c.score)
        return (
          <article className="chunk-card" key={`${c.id}-${c.index}`}>
            <div className="row-between">
              <div className="row" style={{ gap: 6 }}>
                <FileText style={{ color: 'var(--muted)' }} />
                <strong>{c.title}</strong>
                <Badge tone="neutral">#{c.index + 1}</Badge>
              </div>
              {rel && (
                <Badge tone="info" title={`RRF ${rel.raw}`}>
                  {rel.pct}
                </Badge>
              )}
            </div>
            <p>{c.content}</p>
          </article>
        )
      })}
    </div>
  )
}

function Documents({ base }: { base: Base }) {
  const { data, notice } = useConsole()
  const path = 'knowledge-bases/' + base.id + '/'
  const [docs, setDocs] = useState<KbDocument[]>([])
  const [items, setItems] = useState<Chunk[]>()
  const [selectedDoc, setSelectedDoc] = useState<string>('all')
  const [error, setError] = useState('')
  const [adding, setAdding] = useState(false)
  const [deletingDoc, setDeletingDoc] = useState<KbDocument | null>(null)
  const [deletingPending, setDeletingPending] = useState(false)
  const [mode, setMode] = useState<'search' | 'ask'>('ask')
  const [queryText, setQueryText] = useState(QUICK_PROMPTS[0].query)
  const [chunkFilter, setChunkFilter] = useState('')
  const [answer, setAnswer] = useState<{ answer?: string; citations: Chunk[] }>()
  const [version, update] = useState(0)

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
        if (selectedDoc !== 'all' && !docList.some((d) => d.id === selectedDoc)) {
          setSelectedDoc('all')
        }
      })
      .catch((e) => {
        if (!abort.signal.aborted) setError(e instanceof Error ? e.message : String(e))
      })
    return () => abort.abort()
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

  const chatModels = data.models.filter(
    (m) => !m.disabled && (!m.type || ['llm', 'vlm'].includes(m.type)),
  )

  async function confirmRemoveDoc() {
    if (!deletingDoc || deletingPending) return
    setDeletingPending(true)
    try {
      const res = await deleteKbDocument(base.id, deletingDoc.id)
      notice(`已删除「${deletingDoc.title}」（${res.removed_chunks} 片段）`, 'success')
      if (selectedDoc === deletingDoc.id) setSelectedDoc('all')
      setDeletingDoc(null)
      update((v) => v + 1)
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setDeletingPending(false)
    }
  }

  return (
    <>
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
              导入
            </button>
          </div>

          {docs.length > 0 ? (
            <div>
              <div
                className={`doc-item ${selectedDoc === 'all' ? 'active' : ''}`}
                onClick={() => setSelectedDoc('all')}
              >
                <strong>全部文档</strong>
                <Badge tone="neutral">{items?.length ?? 0} 片段</Badge>
              </div>
              {docs.map((doc) => (
                <div
                  key={doc.id}
                  className={`doc-item ${selectedDoc === doc.id ? 'active' : ''}`}
                  onClick={() => setSelectedDoc(doc.id)}
                >
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="row" style={{ gap: 6 }}>
                      <strong>{doc.title}</strong>
                      <Badge tone="neutral">{doc.chunks} 片段</Badge>
                      <small>{doc.chars} 字</small>
                    </div>
                  </div>
                  <button
                    type="button"
                    className="icon-btn danger-ghost btn-sm"
                    title="删除文档"
                    aria-label={`删除 ${doc.title}`}
                    onClick={(e) => {
                      e.stopPropagation()
                      setDeletingDoc(doc)
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <Empty title="暂无文档" />
          )}
        </section>

        <section className="surface surface-tight">
          <div className="toolbar">
            <strong style={{ fontSize: 13 }}>
              {selectedDoc === 'all'
                ? `片段 (${filteredChunks.length})`
                : `${docs.find((d) => d.id === selectedDoc)?.title ?? ''} (${filteredChunks.length})`}
            </strong>
            <div className="search-box">
              <Search />
              <input
                type="search"
                placeholder="筛选片段"
                aria-label="筛选片段"
                value={chunkFilter}
                onChange={(e) => setChunkFilter(e.target.value)}
              />
            </div>
          </div>

          {error && (
            <div className="surface-body">
              <div className="inline-alert" role="alert">
                {error}
              </div>
            </div>
          )}
          {items ? (
            <ChunkList
              items={pagedChunks.pageItems}
              emptyText={chunkFilter ? '无匹配片段' : '暂无片段'}
            />
          ) : (
            <Empty title="加载中…" />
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
                setAnswer(undefined)
                setMode('search')
              }}
            >
              <Search />
              检索
            </button>
          </div>
        </div>

        <div className="row" style={{ gap: 6 }}>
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

        <Form
          key={mode}
          label={mode === 'search' ? '检索' : '提问'}
          submit={async (f) => {
            const body = {
              query: str(f, 'query'),
              top_k: Number(f.get('k')),
              model: str(f, 'model') || undefined,
            }
            setAnswer(undefined)
            setAnswer(
              mode === 'search'
                ? { citations: await request<Chunk[]>(path + mode, body) }
                : await request<{ answer: string; citations: Chunk[] }>(path + mode, body),
            )
          }}
        >
          <label>
            <span>问题</span>
            <textarea
              name="query"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                  e.currentTarget.form?.requestSubmit()
                }
              }}
              rows={3}
              required
            />
          </label>
          <div className={mode === 'ask' ? 'pair' : ''}>
            <label>
              <span>Top-K</span>
              <input name="k" type="number" min="1" max="50" defaultValue="3" required />
            </label>
            {mode === 'ask' && (
              <label>
                <span>模型</span>
                <select name="model" required>
                  <Options items={chatModels} />
                </select>
              </label>
            )}
          </div>
        </Form>

        {answer && (
          <div className="result-panel">
            {answer.answer && (
              <div className="result-block result-answer">
                <div className="result-block-head">
                  <strong>回答</strong>
                  <CopyButton text={answer.answer} />
                </div>
                <p className="whitespace-pre-wrap">{answer.answer}</p>
              </div>
            )}
            <div className="surface surface-tight">
              <div className="surface-head">
                <h3>引用 ({answer.citations.length})</h3>
              </div>
              <ChunkList items={answer.citations} emptyText="无匹配片段" />
            </div>
          </div>
        )}
      </section>

      {deletingDoc && (
        <Modal
          title="确认删除文档"
          size="sm"
          close={() => !deletingPending && setDeletingDoc(null)}
        >
          <p className="confirm-text">
            删除文档 <strong>{deletingDoc.title}</strong>（共 {deletingDoc.chunks} 个片段）？此操作不可恢复。
          </p>
          <div className="form-actions">
            <button
              type="button"
              disabled={deletingPending}
              onClick={() => setDeletingDoc(null)}
            >
              取消
            </button>
            <button
              type="button"
              className="danger"
              disabled={deletingPending}
              onClick={() => void confirmRemoveDoc()}
            >
              {deletingPending ? '删除中…' : '删除'}
            </button>
          </div>
        </Modal>
      )}

      {adding && (
        <Modal title={`导入文档 · ${base.name}`} close={() => setAdding(false)}>
          <Form
            label="导入"
            cancel={() => setAdding(false)}
            submit={async (f) => {
              const file = f.get('file')
              const hasFile = file instanceof File && file.size > 0
              const content = hasFile ? await file.text() : str(f, 'content')
              if (!content.trim()) throw Error('请输入正文或选择文件')
              const r = await request<{ chunks: number }>(path + 'documents', {
                title: str(f, 'title') || (hasFile ? file.name : '文本记录'),
                content,
                chunk_size: Number(f.get('size')),
                overlap: Number(f.get('overlap')),
              })
              notice(`已导入 ${r.chunks} 片段`, 'success')
              setAdding(false)
              setError('')
              update((v) => v + 1)
            }}
          >
            <label>
              <span>标题</span>
              <input name="title" placeholder="留空使用文件名" />
            </label>
            <label>
              <span>文件</span>
              <input type="file" name="file" accept=".txt,.md,.json,.csv" />
            </label>
            <label>
              <span>正文</span>
              <textarea name="content" rows={5} placeholder="粘贴文本内容" />
            </label>
            <div className="pair">
              <label>
                <span>分片大小</span>
                <input name="size" type="number" defaultValue="512" min="64" required />
              </label>
              <label>
                <span>重叠</span>
                <input name="overlap" type="number" defaultValue="48" min="0" required />
              </label>
            </div>
          </Form>
        </Modal>
      )}
      </div>
      <Pagination
        page={pagedChunks.page}
        pageSize={pagedChunks.pageSize}
        total={pagedChunks.total}
        onPageChange={pagedChunks.setPage}
        onPageSizeChange={pagedChunks.setPageSize}
        pageSizeOptions={pagedChunks.pageSizeOptions}
        unit="条"
        label="知识片段"
      />
    </>
  )
}

export default function Knowledge() {
  const { data, refresh, notice } = useConsole()
  const bases = data['knowledge-bases']
  const [selectedId, setSelectedId] = useState('sop')
  const [createOpen, setCreateOpen] = useState(false)
  const base = bases.find((b) => b.id === selectedId) ?? bases[0]

  return (
    <div className="stack">
      <div className="row-between">
        <div className="kb-strip">
          {bases.map((b) => (
            <button
              key={b.id}
              type="button"
              className={`kb-pill ${b.id === base?.id ? 'active' : ''}`}
              onClick={() => setSelectedId(b.id)}
            >
              {b.name}
            </button>
          ))}
        </div>

        <div className="row">
          {base && <Delete kind="knowledge-bases" item={base} />}
          <button type="button" className="primary btn-sm" onClick={() => setCreateOpen(true)}>
            <Plus />
            新建知识库
          </button>
        </div>
      </div>

      {base ? (
        <Documents key={base.id} base={base} />
      ) : (
        <section className="surface">
          <Empty
            title="暂无知识库"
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
                <option value="">本地混合检索</option>
                <Options
                  items={data.models.filter(
                    (m) => !m.disabled && (m.type === 'embedding' || m.engine === 'mock'),
                  )}
                />
              </select>
            </label>
          </Form>
        </Modal>
      )}
    </div>
  )
}
