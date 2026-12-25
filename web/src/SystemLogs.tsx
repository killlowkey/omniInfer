import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowDownWideNarrow,
  ArrowUpNarrowWide,
  ChevronRight,
  ChevronsUpDown,
  Download,
  FileDown,
  FileText,
  Pause,
  Play,
  Radio,
  RefreshCw,
  SlidersHorizontal,
  WrapText,
} from 'lucide-react'
import {
  getDiagnostics,
  getLogLevel,
  getSystemLogs,
  setLogLevel,
  streamSystemLogs,
  type LogLevelResponse,
  type SystemLogEntry,
} from './api'
import {
  Action,
  Badge,
  CopyButton,
  DropdownMenu,
  Empty,
  HighlightText,
  Json,
  SearchInput,
  useConsole,
} from './ui'
import { Pagination, usePagination } from './Pagination'

const LEVEL_OPTIONS = [
  { value: 'debug', label: 'DEBUG+' },
  { value: 'info', label: 'INFO+' },
  { value: 'warn', label: 'WARN+' },
  { value: 'error', label: 'ERROR' },
] as const

const LEVEL_RANK: Record<string, number> = {
  trace: 0,
  debug: 1,
  info: 2,
  warn: 3,
  warning: 3,
  error: 4,
}

const RUNTIME_PRESETS = [
  { value: 'debug,tower_http=info', label: 'DEBUG（详细排障 · 高开销）' },
  { value: 'info,tower_http=warn', label: 'INFO（默认推荐）' },
  { value: 'warn', label: 'WARN（仅告警与错误）' },
  { value: 'error', label: 'ERROR（仅错误）' },
] as const

const FETCH_LIMIT = 300
const BUFFER_MAX = 500

function levelTone(level: string): 'neutral' | 'info' | 'warning' | 'danger' {
  const up = level.toUpperCase()
  if (up === 'ERROR' || up === 'CRITICAL' || up === 'FATAL') return 'danger'
  if (up === 'WARN' || up === 'WARNING') return 'warning'
  if (up === 'INFO') return 'info'
  return 'neutral'
}

function pad2(n: number) {
  return String(n).padStart(2, '0')
}

function pad3(n: number) {
  return String(n).padStart(3, '0')
}

function formatTimeShort(ts: string): string {
  const d = new Date(ts)
  if (Number.isNaN(d.getTime())) return ts
  const now = new Date()
  const sameDay =
    d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() &&
    d.getDate() === now.getDate()
  const hms = `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}.${pad3(d.getMilliseconds())}`
  if (sameDay) return hms
  return `${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${hms}`
}

function formatTimeLocalFull(ts: string): string {
  const d = new Date(ts)
  if (Number.isNaN(d.getTime())) return ts
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}.${pad3(d.getMilliseconds())}`
}

function formatTimeTitle(ts: string): string {
  return `本地时间：${formatTimeLocalFull(ts)}\n原始 UTC：${ts}`
}

function parseRootLevel(directive?: string): string | null {
  if (!directive) return null
  const parts = directive
    .split(',')
    .map((p) => p.trim().toLowerCase())
    .filter(Boolean)
  const root = parts.find((p) => !p.includes('='))
  if (root && root in LEVEL_RANK) return root
  return null
}

function entryKey(e: SystemLogEntry): string {
  return `${e.service}-${e.ts_ms}-${e.seq}`
}

function mergeLogs(incoming: SystemLogEntry[], existing: SystemLogEntry[]): SystemLogEntry[] {
  const seen = new Set<string>()
  const merged: SystemLogEntry[] = []
  for (const item of [...incoming, ...existing]) {
    const k = entryKey(item)
    if (seen.has(k)) continue
    seen.add(k)
    merged.push(item)
    if (merged.length >= BUFFER_MAX) break
  }
  return merged
}

function triggerDownload(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

export default function SystemLogs({ initialRequestId = '' }: { initialRequestId?: string }) {
  const { notice, confirm } = useConsole()
  const [entries, setEntries] = useState<SystemLogEntry[]>([])
  const [bufferedEntries, setBufferedEntries] = useState<SystemLogEntry[]>([])
  const [sources, setSources] = useState<string[]>(['server'])
  const [warnings, setWarnings] = useState<string[]>([])
  const [levelInfo, setLevelInfo] = useState<LogLevelResponse>()
  const [source, setSource] = useState('all')
  const [minLevel, setMinLevel] = useState('info')
  const [requestId, setRequestId] = useState(initialRequestId)
  const [keyword, setKeyword] = useState('')
  const [loading, setLoading] = useState(false)
  const [live, setLive] = useState(true)
  const [sseState, setSseState] = useState<'connected' | 'connecting' | 'manual'>('connecting')
  const [directiveDraft, setDirectiveDraft] = useState('info,tower_http=warn')

  // View controls
  const [sortOrder, setSortOrder] = useState<'desc' | 'asc'>(initialRequestId ? 'asc' : 'desc')
  const [wrapLines, setWrapLines] = useState(false)
  const [expandedKeys, setExpandedKeys] = useState<Set<string>>(() => new Set())
  const prevLevelBeforeReqRef = useRef<string | null>(null)
  const prevReqIdRef = useRef<string>(initialRequestId)

  const isWorkerOnly = source !== 'all' && source !== 'server'

  useEffect(() => {
    if (initialRequestId) {
      setRequestId(initialRequestId)
      setMinLevel('debug')
      setSortOrder('asc')
    }
  }, [initialRequestId])

  // Auto-switch sort order and restore previous minLevel when requestId is set or cleared
  useEffect(() => {
    const prev = prevReqIdRef.current.trim()
    const curr = requestId.trim()
    prevReqIdRef.current = requestId

    if (!prev && curr) {
      setSortOrder('asc')
    } else if (prev && !curr) {
      setSortOrder('desc')
      if (prevLevelBeforeReqRef.current) {
        const restore = prevLevelBeforeReqRef.current
        prevLevelBeforeReqRef.current = null
        setMinLevel(restore)
        notice(`已清除 Request ID 过滤，恢复日志级别为 ${restore.toUpperCase()}+`, 'info')
      }
    }
  }, [requestId, notice])

  const fetchLogs = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true)
      try {
        const res = await getSystemLogs(
          {
            source,
            level: minLevel,
            request_id: requestId.trim() || undefined,
            q: keyword.trim() || undefined,
            limit: FETCH_LIMIT,
          },
          signal,
        )
        if (!signal?.aborted) {
          setEntries(res.entries)
          setBufferedEntries([])
          setExpandedKeys(new Set())
          setSources(res.sources.length ? res.sources : ['server'])
          setWarnings(res.warnings)
          setDirectiveDraft((prev) => (prev ? prev : res.filter))
        }
      } catch (e) {
        if (!signal?.aborted) {
          notice(e instanceof Error ? e.message : String(e), 'error')
        }
      } finally {
        if (!signal?.aborted) setLoading(false)
      }
    },
    [source, minLevel, requestId, keyword, notice],
  )

  const fetchLevel = useCallback(async (signal?: AbortSignal) => {
    try {
      const info = await getLogLevel(signal)
      if (!signal?.aborted) {
        setLevelInfo(info)
        setDirectiveDraft(info.filter)
      }
    } catch {
      // ignore transient error
    }
  }, [])

  useEffect(() => {
    const ctrl = new AbortController()
    void fetchLogs(ctrl.signal)
    void fetchLevel(ctrl.signal)
    return () => ctrl.abort()
  }, [fetchLogs, fetchLevel])

  const displayedEntries = useMemo(() => {
    const copy = [...entries]
    copy.sort((a, b) => {
      const diff = a.ts_ms - b.ts_ms || a.seq - b.seq
      return sortOrder === 'asc' ? diff : -diff
    })
    return copy
  }, [entries, sortOrder])

  const paged = usePagination(displayedEntries, {
    defaultPageSize: 20,
    pageSizeOptions: [20, 50, 100],
    resetDeps: [source, minLevel, requestId, keyword, sortOrder],
  })

  const viewLocked = !live || paged.page > 1 || expandedKeys.size > 0
  const viewLockedRef = useRef(viewLocked)
  viewLockedRef.current = viewLocked

  const flushBuffer = useCallback(() => {
    setBufferedEntries((buf) => {
      if (!buf.length) return buf
      setEntries((prev) => mergeLogs(buf, prev))
      return []
    })
  }, [])

  // Auto-flush buffered logs once view becomes unlocked
  useEffect(() => {
    if (!viewLocked && bufferedEntries.length > 0) {
      flushBuffer()
    }
  }, [viewLocked, bufferedEntries.length, flushBuffer])

  // Real-time SSE stream for control-plane logs when viewing `all` or `server`.
  // Does NOT reconnect when toggling pause / expanding details / changing pages;
  // incoming entries are routed into bufferedEntries whenever viewLockedRef is true.
  useEffect(() => {
    if (isWorkerOnly) {
      setSseState('manual')
      setBufferedEntries([])
      return
    }
    const ctrl = new AbortController()
    let retry: number | undefined
    setSseState('connecting')

    const connect = () => {
      streamSystemLogs(
        {
          level: minLevel,
          request_id: requestId.trim() || undefined,
          q: keyword.trim() || undefined,
        },
        ctrl.signal,
        (entry) => {
          if (viewLockedRef.current) {
            setBufferedEntries((prev) => mergeLogs([entry], prev))
          } else {
            setEntries((prev) => mergeLogs([entry], prev))
          }
        },
        () => setSseState('connected'),
      ).catch(() => {
        if (ctrl.signal.aborted) return
        setSseState('connecting')
        retry = window.setTimeout(connect, 3000)
      })
    }
    connect()
    return () => {
      ctrl.abort()
      if (retry !== undefined) clearTimeout(retry)
    }
  }, [isWorkerOnly, minLevel, requestId, keyword])

  const counts = useMemo(() => {
    let errors = 0
    let warns = 0
    for (const e of entries) {
      const up = e.level.toUpperCase()
      if (up === 'ERROR' || up === 'CRITICAL' || up === 'FATAL') errors += 1
      else if (up === 'WARN' || up === 'WARNING') warns += 1
    }
    return { errors, warns }
  }, [entries])

  // Check if view filter level is lower than cluster runtime collection level
  const runtimeRootLevel = useMemo(() => parseRootLevel(levelInfo?.filter), [levelInfo?.filter])
  const levelMismatch = useMemo(() => {
    if (!runtimeRootLevel) return false
    const viewRank = LEVEL_RANK[minLevel.toLowerCase()] ?? 2
    const runtimeRank = LEVEL_RANK[runtimeRootLevel] ?? 2
    return viewRank < runtimeRank
  }, [minLevel, runtimeRootLevel])

  const pageKeys = useMemo(() => paged.pageItems.map(entryKey), [paged.pageItems])
  const allPageExpanded = pageKeys.length > 0 && pageKeys.every((k) => expandedKeys.has(k))

  function toggleExpandAllPage() {
    setExpandedKeys((prev) => {
      const next = new Set(prev)
      if (allPageExpanded) {
        for (const k of pageKeys) next.delete(k)
      } else {
        for (const k of pageKeys) next.add(k)
      }
      return next
    })
  }

  function toggleExpandOne(k: string, open: boolean) {
    setExpandedKeys((prev) => {
      const next = new Set(prev)
      if (open) next.add(k)
      else next.delete(k)
      return next
    })
  }

  function exportJsonl() {
    const lines = displayedEntries.map((e) => JSON.stringify(e)).join('\n')
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
    triggerDownload(`omni-logs-${stamp}.jsonl`, lines, 'application/x-ndjson;charset=utf-8')
    notice(`已导出 ${displayedEntries.length} 条 JSONL 日志`, 'success')
  }

  function exportPlainLog() {
    const lines = displayedEntries
      .map((e) => {
        const req = e.request_id ? ` [${e.request_id}]` : ''
        const fields =
          e.fields && Object.keys(e.fields).length > 0 ? ` ${JSON.stringify(e.fields)}` : ''
        return `${formatTimeLocalFull(e.ts)} [${e.level.toUpperCase()}] [${e.service}]${req} ${e.target}: ${e.message}${fields}`
      })
      .join('\n')
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
    triggerDownload(`omni-logs-${stamp}.log`, lines, 'text/plain;charset=utf-8')
    notice(`已导出 ${displayedEntries.length} 条文本日志 (.log)`, 'success')
  }

  const lockReasons: string[] = []
  if (!live) lockReasons.push('已手动暂停')
  if (paged.page > 1) lockReasons.push(`第 ${paged.page} 页`)
  if (expandedKeys.size > 0) lockReasons.push(`已展开 ${expandedKeys.size} 条详情`)

  return (
    <div className="stack">
      <section className="surface surface-tight">
        <div className="surface-head" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <h2>系统日志 ({entries.length})</h2>
            {isWorkerOnly ? (
              <Badge tone="neutral" title="Worker 节点日志暂不支持实时 SSE 推送，请点击刷新手动获取">
                手动刷新模式
              </Badge>
            ) : !live ? (
              <Badge tone="warning">
                <Pause />
                已暂停
              </Badge>
            ) : sseState === 'connected' ? (
              <Badge tone="success">
                <Radio />
                实时
              </Badge>
            ) : (
              <Badge tone="warning">
                <Radio />
                连接中
              </Badge>
            )}
            {counts.errors > 0 && <Badge tone="danger">ERROR {counts.errors}</Badge>}
            {counts.warns > 0 && <Badge tone="warning">WARN {counts.warns}</Badge>}
            {levelInfo?.file && (
              <span className="mono-pill" title="日志落盘路径">
                {levelInfo.file}
              </span>
            )}
          </div>

          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn-sm"
              disabled={isWorkerOnly}
              onClick={() => setLive((v) => !v)}
              title={
                isWorkerOnly
                  ? '查看 Worker 日志不支持实时 SSE 推送，请使用“刷新”手动拉取'
                  : live
                    ? '暂停实时滚动（新日志会进入缓冲队列不丢失）'
                    : '恢复实时推送并加载缓冲日志'
              }
            >
              {live ? <Pause /> : <Play />}
              {live ? '暂停' : '实时'}
            </button>
            <button
              type="button"
              className="btn-sm"
              disabled={loading}
              onClick={() => void fetchLogs()}
            >
              <RefreshCw className={loading ? 'animate-spin' : ''} />
              刷新
            </button>
            <DropdownMenu
              ariaLabel="导出日志格式"
              trigger={
                <>
                  <FileDown />
                  导出 ({displayedEntries.length})
                </>
              }
              items={[
                {
                  label: `导出文本日志 (.log · ${displayedEntries.length} 条)`,
                  icon: <FileText />,
                  disabled: !displayedEntries.length,
                  onClick: exportPlainLog,
                },
                {
                  label: `导出结构化日志 (.jsonl · ${displayedEntries.length} 条)`,
                  icon: <FileDown />,
                  disabled: !displayedEntries.length,
                  onClick: exportJsonl,
                },
              ]}
            />
            <Action
              size="sm"
              variant="primary"
              run={async () => {
                const bundle = await getDiagnostics()
                const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
                triggerDownload(
                  `omni-diagnostics-${stamp}.json`,
                  JSON.stringify(bundle, null, 2),
                  'application/json;charset=utf-8',
                )
                notice('诊断包已下载（敏感凭据已自动脱敏）', 'success')
              }}
            >
              <Download />
              导出诊断包
            </Action>
          </div>
        </div>

        {/* 查询过滤工具栏 */}
        <div className="toolbar" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <select
              aria-label="日志来源"
              value={source}
              onChange={(e) => setSource(e.target.value)}
              style={{ width: 'auto', minWidth: 130 }}
            >
              <option value="all">全部节点</option>
              <option value="server">仅控制面 (server)</option>
              <option value="workers">全部 Worker</option>
              {sources
                .filter((s) => s !== 'server')
                .map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
            </select>

            <div className="row" style={{ gap: 4 }}>
              <small className="muted" style={{ whiteSpace: 'nowrap' }}>
                视图过滤：
              </small>
              <div className="tabs" role="tablist" aria-label="前端查询过滤级别">
                {LEVEL_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={minLevel === opt.value}
                    onClick={() => {
                      prevLevelBeforeReqRef.current = null
                      setMinLevel(opt.value)
                    }}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <SearchInput
              value={requestId}
              delay={350}
              onChange={setRequestId}
              placeholder="Request ID (req-...)"
              ariaLabel="按 Request ID 筛选"
              style={{ minWidth: 185 }}
            />
            <SearchInput
              value={keyword}
              delay={350}
              onChange={setKeyword}
              placeholder="关键词 / 模块名（Enter 立即查）"
              ariaLabel="搜索日志"
              style={{ minWidth: 210 }}
            />
            <button
              type="button"
              className="btn-sm ghost"
              onClick={() => setSortOrder((o) => (o === 'desc' ? 'asc' : 'desc'))}
              title={
                sortOrder === 'desc'
                  ? '当前：时间倒序（最新在前），点击切换为时间正序'
                  : '当前：时间正序（从早到晚），点击切换为时间倒序'
              }
            >
              {sortOrder === 'desc' ? <ArrowDownWideNarrow /> : <ArrowUpNarrowWide />}
              {sortOrder === 'desc' ? '最新在前' : '从早到晚'}
            </button>
            <button
              type="button"
              className={`btn-sm ${wrapLines ? '' : 'ghost'}`}
              aria-pressed={wrapLines}
              onClick={() => setWrapLines((v) => !v)}
              title="切换单行省略与自动折行"
            >
              <WrapText />
              自动折行
            </button>
            <button
              type="button"
              className="btn-sm ghost"
              disabled={!pageKeys.length}
              onClick={toggleExpandAllPage}
              title={allPageExpanded ? '收起本页全部日志详情' : '展开本页全部日志详情'}
            >
              <ChevronsUpDown />
              {allPageExpanded ? '全部收起' : '全部展开'}
            </button>
          </div>
        </div>

        {/* 集群运行时采集级别（与前端视图过滤清晰隔离） */}
        <div
          className="list-row"
          style={{
            background: 'var(--surface-2)',
            flexWrap: 'wrap',
            gap: 8,
            borderTop: '1px solid var(--sep)',
          }}
        >
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <SlidersHorizontal style={{ width: 14, height: 14, color: 'var(--ink-2)' }} />
            <small style={{ fontWeight: 600, color: 'var(--ink-strong)' }}>
              集群采集级别（全集群热生效）
            </small>
            {levelInfo && (
              <span className="mono-pill" title="当前生效的服务端 tracing 过滤指令">
                {levelInfo.filter}
              </span>
            )}
            <small className="muted">控制服务端实际写入与采集的最低级别，区别于上方视图过滤</small>
          </div>
          <div className="row" style={{ gap: 6, marginLeft: 'auto', flexWrap: 'wrap' }}>
            <select
              aria-label="切换集群采集级别"
              value={directiveDraft}
              onChange={(e) => setDirectiveDraft(e.target.value)}
              style={{ width: 'auto', minWidth: 195 }}
            >
              {!RUNTIME_PRESETS.some((p) => p.value === directiveDraft) && (
                <option value={directiveDraft}>{directiveDraft}</option>
              )}
              {RUNTIME_PRESETS.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label}
                </option>
              ))}
            </select>
            <Action
              size="sm"
              run={async () => {
                const isDebug =
                  directiveDraft.toLowerCase().includes('debug') ||
                  directiveDraft.toLowerCase().includes('trace')
                if (isDebug) {
                  const ok = await confirm({
                    title: '确认全集群热切换为 DEBUG 采集级别',
                    message:
                      '开启全集群 DEBUG 日志将同时应用到控制面与所有 Worker 节点，可能产生海量日志并影响磁盘空间与推理性能，确定开启吗？',
                    tone: 'warning',
                    impacts: [
                      `目标采集指令：${directiveDraft}`,
                      '磁盘与 I/O 开销显著上升，高并发推理时可能带来延迟抖动',
                      '排障完成后请及时切回 INFO（默认推荐）',
                    ],
                    confirmText: '确认开启 DEBUG',
                  })
                  if (!ok) return
                }
                const res = await setLogLevel(directiveDraft, true)
                await fetchLevel()
                notice(
                  `集群采集级别已生效：${res.filter}${res.workers.length ? `（已同步 ${res.workers.length} 个 Worker）` : ''}`,
                  'success',
                )
              }}
            >
              应用到集群
            </Action>
          </div>
        </div>

        {/* 过滤级别低于采集级别提醒 */}
        {levelMismatch && runtimeRootLevel && (
          <div
            className="inline-alert"
            role="note"
            style={{
              margin: '10px 14px 0',
              background: 'var(--warn-soft)',
              borderColor: 'rgba(245, 158, 11, 0.35)',
              color: 'var(--ink-strong)',
            }}
          >
            <AlertTriangle style={{ color: 'var(--warn)' }} />
            <span className="grow">
              当前视图过滤级别为 <strong>{minLevel.toUpperCase()}+</strong>，但集群实际采集级别为{' '}
              <strong>{runtimeRootLevel.toUpperCase()}</strong>
              ，低于采集级别的日志（如 DEBUG）尚未被服务端记录。如需排查更细日志，请先在上方调整「集群采集级别」。
            </span>
          </div>
        )}

        {warnings.length > 0 && (
          <div className="inline-alert" style={{ margin: '10px 14px 0' }}>
            <AlertTriangle />
            <span className="grow">{warnings.join(' · ')}</span>
          </div>
        )}

        {/* 缓存截断提示 */}
        {entries.length >= FETCH_LIMIT && (
          <div
            className="row-between"
            style={{
              margin: '10px 14px 0',
              padding: '6px 12px',
              borderRadius: 8,
              background: 'var(--surface-2)',
              border: '1px solid var(--sep)',
              fontSize: 12,
              color: 'var(--ink-2)',
            }}
          >
            <span>
              当前列表已达视图上限（{entries.length} / {entries.length >= BUFFER_MAX ? BUFFER_MAX : FETCH_LIMIT} 条），更早的日志已被截断。建议通过 Request ID、关键词或来源进一步缩小范围，或下载诊断包查看完整日志文件。
            </span>
          </div>
        )}

        {/* 视图锁定与 SSE 缓冲队列浮条 */}
        {!isWorkerOnly && bufferedEntries.length > 0 && (
          <div className="feed-buffer-bar" style={{ margin: '10px 14px 0' }}>
            <span>
              已锁定视图{lockReasons.length ? `（${lockReasons.join(' · ')}）` : ''} · 新增{' '}
              <strong>{bufferedEntries.length}</strong> 条日志
            </span>
            <div className="row" style={{ gap: 6 }}>
              <button
                type="button"
                className="btn-sm primary"
                onClick={() => {
                  flushBuffer()
                  if (sortOrder === 'desc') paged.setPage(1)
                }}
              >
                立即加载 ({bufferedEntries.length})
              </button>
              {!live && (
                <button
                  type="button"
                  className="btn-sm"
                  onClick={() => {
                    flushBuffer()
                    setLive(true)
                    if (sortOrder === 'desc') paged.setPage(1)
                  }}
                >
                  恢复实时
                </button>
              )}
            </div>
          </div>
        )}

        {!displayedEntries.length ? (
          <Empty title={loading ? '正在加载日志…' : '暂无匹配的日志'} />
        ) : (
          <div>
            {paged.pageItems.map((entry) => {
              const key = entryKey(entry)
              const hasFields = entry.fields && Object.keys(entry.fields).length > 0
              const isOpen = expandedKeys.has(key)
              return (
                <details
                  className="event-row"
                  key={key}
                  open={isOpen}
                  onToggle={(ev) => {
                    const nextOpen = (ev.currentTarget as HTMLDetailsElement).open
                    if (nextOpen !== isOpen) toggleExpandOne(key, nextOpen)
                  }}
                >
                  <summary className="event-summary" style={wrapLines ? { alignItems: 'flex-start' } : undefined}>
                    <Badge tone={levelTone(entry.level)}>{entry.level}</Badge>
                    <span className="mono-pill">{entry.service}</span>
                    {entry.request_id && (
                      <button
                        type="button"
                        className="mono-pill"
                        style={{
                          cursor: 'pointer',
                          border: '1px solid var(--sep)',
                          background: 'transparent',
                        }}
                        title="点击按此 Request ID 串联全链路（自动切换为 DEBUG+ 与时间正序）"
                        onClick={(ev) => {
                          ev.preventDefault()
                          ev.stopPropagation()
                          const targetReq = entry.request_id ?? ''
                          if (!targetReq) return
                          if (!requestId.trim() && minLevel !== 'debug') {
                            prevLevelBeforeReqRef.current = minLevel
                          }
                          setRequestId(targetReq)
                          setMinLevel('debug')
                          setSortOrder('asc')
                          notice(
                            `已按 ${targetReq} 串联过滤（自动切为 DEBUG+ 与时间正序，清空可恢复）`,
                            'info',
                          )
                        }}
                      >
                        {entry.request_id}
                      </button>
                    )}
                    <span
                      className="mono"
                      style={{
                        fontSize: 11.5,
                        color: 'var(--ink-3)',
                        maxWidth: 180,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                      title={entry.target}
                    >
                      <HighlightText text={entry.target} query={keyword} />
                    </span>
                    <span
                      className="grow"
                      style={
                        wrapLines
                          ? {
                              fontSize: 12.5,
                              color: 'var(--ink)',
                              whiteSpace: 'pre-wrap',
                              wordBreak: 'break-word',
                            }
                          : {
                              fontSize: 12.5,
                              color: 'var(--ink)',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                            }
                      }
                      title={entry.message}
                    >
                      <HighlightText text={entry.message} query={keyword} />
                    </span>
                    <small className="mono" title={formatTimeTitle(entry.ts)}>
                      {formatTimeShort(entry.ts)}
                    </small>
                    <ChevronRight className="event-chevron" />
                  </summary>
                  <div className="event-detail stack-sm">
                    <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        <small className="mono" title={formatTimeTitle(entry.ts)}>
                          本地 {formatTimeLocalFull(entry.ts)}
                        </small>
                        <small className="mono muted">UTC {entry.ts}</small>
                        <span className="mono-pill">
                          <HighlightText text={entry.target} query={keyword} />
                        </span>
                        {entry.request_id && (
                          <CopyButton text={entry.request_id} label="复制 Request ID" />
                        )}
                      </div>
                      <CopyButton text={JSON.stringify(entry, null, 2)} label="复制 JSON" />
                    </div>
                    <div style={{ fontSize: 13, whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
                      <HighlightText text={entry.message} query={keyword} />
                    </div>
                    {hasFields && <Json value={entry.fields} />}
                  </div>
                </details>
              )
            })}
          </div>
        )}
      </section>

      <Pagination
        page={paged.page}
        pageSize={paged.pageSize}
        total={paged.total}
        onPageChange={paged.setPage}
        onPageSizeChange={paged.setPageSize}
        pageSizeOptions={paged.pageSizeOptions}
        unit="条"
        label="系统日志"
      />
    </div>
  )
}
