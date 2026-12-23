import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { Inbox, LoaderCircle, Trash2, X } from 'lucide-react'
import { remove, type Data, type Entity, type Resources } from './api'

export const Console = createContext<{
  data: Data
  refresh: () => void
  notice: (message: string) => void
  live: string
}>(null!)
export const useConsole = () => useContext(Console)
export function Modal({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current?.showModal()
  }, [])
  return (
    <dialog aria-label={title} ref={ref} onCancel={close}>
      <div className="heading">
        <h2>{title}</h2>
        <button aria-label="关闭" onClick={close}>
          <X />
        </button>
      </div>
      <div className="stack">{children}</div>
    </dialog>
  )
}
export function Action({
  run,
  children,
  primary = false,
  disabled = false,
}: {
  run: () => Promise<unknown>
  children: ReactNode
  primary?: boolean
  disabled?: boolean
}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  async function act() {
    setError('')
    setPending(true)
    try {
      await run()
    } catch (e) {
      setError(String(e))
    } finally {
      setPending(false)
    }
  }
  return (
    <>
      <button className={primary ? 'primary' : ''} onClick={act} disabled={disabled || pending}>
        {pending && <LoaderCircle className="animate-spin" />}
        {children}
      </button>
      {error && <span role="alert">{error}</span>}
    </>
  )
}
export function Form({
  submit,
  label,
  children,
}: {
  submit: (form: FormData) => Promise<void>
  label: string
  children: ReactNode
}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  return (
    <form
      className="stack"
      onSubmit={async (e) => {
        e.preventDefault()
        if (pending) return
        setPending(true)
        setError('')
        try {
          await submit(new FormData(e.currentTarget))
        } catch (e) {
          setError(String(e))
        } finally {
          setPending(false)
        }
      }}
    >
      {children}
      {error && <span role="alert">{error}</span>}
      <button className="primary justify-self-end" disabled={pending}>
        {pending && <LoaderCircle className="animate-spin" />}
        {label}
      </button>
    </form>
  )
}
export function Delete({
  kind,
  item,
  done,
  disabled,
}: {
  kind: keyof Resources
  item: Entity
  done?: () => void
  disabled?: boolean
}) {
  const { refresh, notice } = useConsole()
  return (
    <Action
      disabled={disabled}
      run={async () => {
        if (window.confirm('确定删除「' + item.name + '」？此操作无法撤销。')) {
          await remove(kind, item.id)
          done?.()
          refresh()
          notice('已删除 ' + item.name)
        }
      }}
    >
      <Trash2 aria-label={'删除 ' + item.name} />
    </Action>
  )
}
export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="empty">
      <Inbox size={30} />
      {children}
    </div>
  )
}
export function Options({ items }: { items: Entity[] }) {
  return items.map((i) => (
    <option key={i.id} value={i.id}>
      {i.name}
    </option>
  ))
}
export function Identity({ item }: { item?: Entity }) {
  return (
    <div className="pair">
      <label>
        名称
        <input name="name" required defaultValue={item?.name} />
      </label>
      <label>
        标识 ID
        <input
          name="id"
          readOnly={!!item}
          pattern="[a-zA-Z0-9_.\\-]+"
          maxLength={128}
          defaultValue={item?.id}
          placeholder="留空自动生成"
        />
      </label>
    </div>
  )
}
export function identity(f: FormData, items: Entity[], editing?: Entity) {
  const name = str(f, 'name'),
    id = str(f, 'id')
  if (!name) throw Error('请输入名称')
  if (!editing && items.some((i) => i.id === id)) throw Error('该 ID 已存在')
  return { name, id }
}
export const str = (f: FormData, k: string) => String(f.get(k) ?? '').trim()
export const csv = (v: string) =>
  v
    .split(/[,，\n]/)
    .map((x) => x.trim())
    .filter(Boolean)
export const time = (sec: number) => new Date(sec * 1000).toLocaleString('zh-CN', { hour12: false })
export function Json({ value }: { value: unknown }) {
  return value === undefined ? null : <pre>{JSON.stringify(value, null, 2)}</pre>
}
export function Upload() {
  return (
    <label>
      测试图片
      <input type="file" name="image" accept="image/jpeg,image/png,image/webp" />
    </label>
  )
}
export async function readImage(f: FormData, full = false) {
  const file = f.get('image')
  if (!(file instanceof File) || !file.size) return
  if (file.size > 11 * 1024 * 1024) throw Error('请选择小于 11 MB 的图片')
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(full ? String(reader.result) : String(reader.result).split(',')[1])
    reader.onerror = () => reject(Error('图片读取失败'))
    reader.readAsDataURL(file)
  })
}
