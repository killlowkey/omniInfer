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

const QUICK_PROMPTS = [
  '人员入侵后应如何处置？',
  '发现烟火时的现场应急步骤是什么？',
  '工业质检发现缺陷怎么分级与隔离？',
]

function ChunkList({ items, emptyText }: { items: Chunk[]; emptyText: string }) {
  if (!items.length) return <Empty description={emptyText} />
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
                <Badge tone="neutral">片段 #{c.index + 1}</Badge>
              </div>
              {rel && (
                <Badge tone="info" title={`RRF 混合得分 ${rel.raw}`}>
                  匹配度 {rel.pct}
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
  const [mode, setMode] = useState<'search' | 'ask'>('ask')
  const [queryText, setQueryText] = useState(QUICK_PROMPTS[0])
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

  const chatModels = data.models.filter((m) => !m.type || ['llm', 'vlm'].includes(m.type))

  async function removeDoc(doc: KbDocument) {
    try {
      const res = await deleteKbDocument(base.id, doc.id)
      notice(`已删除「${doc.title}」（${res.removed_chunks} 个片段）`, 'success')
      if (selectedDoc === doc.id) setSelectedDoc('all')
      update((v) => v + 1)
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    }
  }

  return (
    <div className="kb-grid">
      <div className="stack">
        <section className="surface surface-tight">
          <div className="surface-head">
            <div>
              <h2>文档目录 ({docs.length})</h2>
              <small>向量引擎：{base.embedding_model || '本地哈希混合检索'}</small>
            </div>
            <button type="button" className="primary pill btn-sm" onClick={() => setAdding(true)}>
              <FilePlus />
              导入文档
            </button>
          </div>

          {docs.length > 0 ? (
            <div>
              <div
                className={`doc-item ${selectedDoc === 'all' ? 'active' : ''}`}
                onClick={() => setSelectedDoc('all')}
              >
                <div>
                  <strong>全部文档</strong>
                  <small>{items?.length ?? 0} 个知识片段</small>
                </div>
                <Badge tone="neutral">{docs.length} 篇</Badge>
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
                    <small
                      style={{
                        marginTop: 2,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {doc.preview}
                    </small>
                  </div>
                  <button
                    type="button"
                    className="icon-btn danger-ghost btn-sm"
                    title={`删除文档 ${doc.title}`}
                    aria-label={`删除文档 ${doc.title}`}
                    onClick={(e) => {
                      e.stopPropagation()
                      void removeDoc(doc)
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <Empty description="暂无文档，点击右上角导入" />
          )}
        </section>

        <section className="surface surface-tight">
          <div className="toolbar">
            <strong style={{ fontSize: 13.5 }}>
              {selectedDoc === 'all'
                ? `全部片段 (${filteredChunks.length})`
                : `${docs.find((d) => d.id === selectedDoc)?.title ?? '文档'} (${filteredChunks.length})`}
            </strong>
            <div className="search-box">
              <Search />
              <input
                type="search"
                placeholder="筛选切片内容"
                aria-label="筛选文档片段"
                value={chunkFilter}
                onChange={(e) => setChunkFilter(e.target.value)}
              />
            </div>
          </div>

          {error && (
            <div style={{ padding: 14 }}>
              <div className="inline-alert" role="alert">
                {error}
              </div>
            </div>
          )}
          {items ? (
            <ChunkList
              items={filteredChunks}
              emptyText={chunkFilter ? '无匹配片段' : '暂无文档片段'}
            />
          ) : (
            <div style={{ padding: 28, textAlign: 'center' }}>
              <small>正在加载文档片段…</small>
            </div>
          )}
        </section>
      </div>

      <section className="surface stack">
        <div className="row-between">
          <h2>检索与问答</h2>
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
              知识问答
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
              混合检索
            </button>
          </div>
        </div>

        <div className="row" style={{ gap: 6 }}>
          {QUICK_PROMPTS.map((q) => (
            <button
              key={q}
              type="button"
              className="btn-sm"
              style={{ fontSize: 12 }}
              onClick={() => setQueryText(q)}
            >
              {q.slice(0, 12)}…
            </button>
          ))}
        </div>

        <Form
          key={mode}
          label={mode === 'search' ? '执行混合检索' : '生成带引用回答'}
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
            <span>测试问题</span>
            <textarea
              name="query"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              rows={3}
              required
            />
          </label>
          <div className={mode === 'ask' ? 'pair' : ''}>
            <label>
              <span>召回片段数 (Top-K)</span>
              <input name="k" type="number" min="1" max="50" defaultValue="3" required />
            </label>
            {mode === 'ask' && (
              <label>
                <span>问答模型</span>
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
                  <CopyButton text={answer.answer} label="复制" />
                </div>
                <p className="whitespace-pre-wrap">{answer.answer}</p>
              </div>
            )}
            <div className="surface surface-tight">
              <div className="surface-head">
                <h3>引用来源 ({answer.citations.length})</h3>
              </div>
              <ChunkList items={answer.citations} emptyText="未检索到相关文档片段" />
            </div>
          </div>
        )}
      </section>

      {adding && (
        <Modal title={`导入文档 · ${base.name}`} close={() => setAdding(false)}>
          <Form
            label="导入并切片"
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
              notice(`已导入 ${r.chunks} 个片段`, 'success')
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
              <span>上传文件（.txt / .md / .json / .csv）</span>
              <input type="file" name="file" accept=".txt,.md,.json,.csv" />
            </label>
            <label>
              <span>或直接粘贴正文</span>
              <textarea name="content" rows={5} placeholder="支持长文本自动按段落与句号切分…" />
            </label>
            <div className="pair">
              <label>
                <span>分片长度</span>
                <input name="size" type="number" defaultValue="512" min="64" required />
              </label>
              <label>
                <span>重叠长度</span>
                <input name="overlap" type="number" defaultValue="48" min="0" required />
              </label>
            </div>
          </Form>
        </Modal>
      )}
    </div>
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
          {bases.map((b) => {
            const active = b.id === base?.id
            return (
              <button
                key={b.id}
                type="button"
                className={`kb-pill ${active ? 'active' : ''}`}
                onClick={() => setSelectedId(b.id)}
              >
                <span>{b.name}</span>
              </button>
            )
          })}
        </div>

        <div className="row">
          {base && <Delete kind="knowledge-bases" item={base} />}
          <button type="button" className="primary pill btn-sm" onClick={() => setCreateOpen(true)}>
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
              <button type="button" className="primary pill" onClick={() => setCreateOpen(true)}>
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
            <Identity idPlaceholder="如：factory-sop" />
            <label>
              <span>向量模型</span>
              <select name="model">
                <option value="">本地哈希混合检索</option>
                <Options
                  items={data.models.filter((m) => m.type === 'embedding' || m.engine === 'mock')}
                />
              </select>
            </label>
          </Form>
        </Modal>
      )}
    </div>
  )
}
