import { useEffect, useState } from 'react'
import { BookOpen, FilePlus, Plus } from 'lucide-react'
import { request, save, type Base, type Chunk } from './api'
import { Delete, Empty, Form, identity, Identity, Modal, Options, str, useConsole } from './ui'

function Chunks({ items }: { items: Chunk[] }) {
  return items.length ? (
    items.map((c) => (
      <article key={c.id}>
        <h3>
          {c.title} <span className="tag">片段 {c.index + 1}</span>{' '}
          {c.score !== undefined && '相关度 ' + c.score.toFixed(3)}
        </h3>
        <p className="whitespace-pre-wrap">{c.content}</p>
      </article>
    ))
  ) : (
    <Empty>暂无片段，请检查文档和检索内容</Empty>
  )
}
function Documents({ base }: { base: Base }) {
  const { data, notice } = useConsole()
  const path = 'knowledge-bases/' + base.id + '/'
  const [items, setItems] = useState<Chunk[]>()
  const [error, setError] = useState('')
  const [adding, setAdding] = useState(false)
  const [mode, setMode] = useState('search')
  const [answer, setAnswer] = useState<{ answer?: string; citations: Chunk[] }>()
  const [version, update] = useState(0)
  useEffect(() => {
    const abort = new AbortController()
    request<Chunk[]>(path + 'chunks', undefined, abort.signal)
      .then(setItems)
      .catch((e) => {
        if (!abort.signal.aborted) setError(String(e))
      })
    return () => abort.abort()
  }, [path, version])
  return (
    <div className="split">
      <section>
        <div className="heading">
          <h2>文档片段 {items?.length}</h2>
          <button onClick={() => setAdding(true)}>
            <FilePlus />
            导入文档
          </button>
        </div>
        {error && <span role="alert">{error}</span>}
        {items && <Chunks items={items} />}
      </section>
      <section className="stack">
        <div className="row">
          {['search', 'ask'].map((x) => (
            <button
              key={x}
              aria-pressed={mode === x}
              onClick={() => {
                setAnswer(undefined)
                setMode(x)
              }}
            >
              {x === 'search' ? '检索测试' : '知识问答'}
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
            问题
            <textarea name="query" defaultValue="人员入侵后应如何处置？" required />
          </label>
          <label>
            返回片段数
            <input name="k" type="number" min="1" max="50" defaultValue="3" required />
          </label>
          {mode === 'ask' && (
            <label>
              问答模型
              <select name="model" required>
                <Options items={data.models.filter((m) => !m.type || ['llm', 'vlm'].includes(m.type))} />
              </select>
            </label>
          )}
        </Form>
        {answer && (
          <div>
            {answer.answer && <p className="answer">{answer.answer}</p>}
            <h3>引用来源</h3>
            <Chunks items={answer.citations} />
          </div>
        )}
      </section>
      {adding && (
        <Modal title="导入文档" close={() => setAdding(false)}>
          <Form
            label="分片入库"
            submit={async (f) => {
              const file = f.get('file'),
                hasFile = file instanceof File && file.size > 0
              const content = hasFile ? await file.text() : str(f, 'content')
              if (!content.trim()) throw Error('请输入正文或选择文件')
              const r = await request<{ chunks: number }>(path + 'documents', {
                title: str(f, 'title') || (hasFile ? file.name : '文本记录'),
                content,
                chunk_size: Number(f.get('size')),
                overlap: Number(f.get('overlap')),
              })
              notice('已导入 ' + r.chunks + ' 个片段')
              setAdding(false)
              setError('')
              update((v) => v + 1)
            }}
          >
            <label>
              文档标题
              <input name="title" placeholder="默认使用文件名" />
            </label>
            <label>
              粘贴正文
              <textarea name="content" />
            </label>
            <label>
              上传文件（选中文件后将使用文件内容）
              <input type="file" name="file" accept=".txt,.md,.json" />
            </label>
            <div className="pair">
              <label>
                分片长度
                <input name="size" type="number" defaultValue="512" min="1" required />
              </label>
              <label>
                重叠长度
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
  const { data, refresh } = useConsole()
  const bases = data['knowledge-bases']
  const [id, select] = useState('sop'),
    [open, setOpen] = useState(false)
  const base = bases.find((b) => b.id === id) ?? bases[0]
  return (
    <div className="stack">
      <div className="heading">
        <div className="row">
          <BookOpen />
          {base && (
            <>
              <select aria-label="当前知识库" value={base.id} onChange={(e) => select(e.target.value)}>
                <Options items={bases} />
              </select>
              <small>{base.embedding_model || '本地哈希'}</small>
              <Delete kind="knowledge-bases" item={base} />
            </>
          )}
        </div>
        <button className="primary" onClick={() => setOpen(true)}>
          <Plus />
          新建知识库
        </button>
      </div>
      {base ? <Documents key={base.id} base={base} /> : <Empty>新建知识库后可导入文档</Empty>}
      {open && (
        <Modal title="新建知识库" close={() => setOpen(false)}>
          <Form
            label="创建"
            submit={async (f) => {
              const b = await save('knowledge-bases', {
                ...identity(f, bases),
                embedding_model: str(f, 'model') || undefined,
              })
              select(b.id)
              refresh()
              setOpen(false)
            }}
          >
            <Identity />
            <label>
              向量模型
              <select name="model">
                <option value="">本地哈希</option>
                <Options items={data.models.filter((m) => m.type === 'embedding' || m.engine === 'mock')} />
              </select>
            </label>
          </Form>
        </Modal>
      )}
    </div>
  )
}
