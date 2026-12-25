import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  ChevronRight,
  Download,
  FileDown,
  Pause,
  Play,
  Radio,
  RefreshCw,
  Search,
  SlidersHorizontal,
  X,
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
import { Action, Badge, CopyButton, Empty, Json, useConsole } from './ui'
import { Pagination, usePagination } from './Pagination'

const LEVEL_OPTIONS = [
  { value: 'debug', label: 'DEBUG+' },
  { value: 'info', label: 'INFO+' },
  { value: 'warn', label: 'WARN+' },
  { value: 'error', label: 'ERROR' },
] as const

const RUNTIME_PRESETS = [
  { value: 'debug,tower_http=info', label: 'DEBUG（详细排障）' },
  { value: 'info,tower_http=warn', label: 'INFO（默认）' },
  { value: 'warn', label: 'WARN（仅告警与错误）' },
  { value: 'error', label: 'ERROR（仅错误）' },
] as const

function levelTone(level: string): 'neutral' | 'info' | 'warning' | 'danger' {
  const up = level.toUpperCase()
  if (up === 'ERROR' || up === 'CRITICAL' || up === 'FATAL') return 'danger'
  if (up === 'WARN' || up === 'WARNING') return 'warning'
  if (up === 'INFO') return 'info'
  return 'neutral'
}

function formatTimeShort(ts: string): string {
  const idx = ts.indexOf('T')
  if (idx === -1) return ts
  return ts.slice(idx + 1).replace('Z', '')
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
  const { notice } = useConsole()
  const [entries, setEntries] = useState<SystemLogEntry[]>([])
  const [sources, setSources] = useState<string[]>(['server'])
  const [warnings, setWarnings] = useState<string[]>([])
  const [levelInfo, setLevelInfo] = useState<LogLevelResponse>()
  const [source, setSource] = useState('all')
  const [minLevel, setMinLevel] = useState('info')
  const [requestId, setRequestId] = useState(initialRequestId)
  const [keyword, setKeyword] = useState('')
  const [loading, setLoading] = useState(false)
  const [live, setLive] = useState(true)
  const [sseState, setSseState] = useState<'connected' | 'connecting' | 'paused'>('connecting')
  const [directiveDraft, setDirectiveDraft] = useState('info,tower_http=warn')

  useEffect(() => {
    if (initialRequestId) {
      setRequestId(initialRequestId)
      setMinLevel('debug')
    }
  }, [initialRequestId])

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
            limit: 300,
          },
          signal,
        )
        if (!signal?.aborted) {
          setEntries(res.entries)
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

  // Real-time SSE stream for control-plane logs when viewing `all` or `server`
  useEffect(() => {
    if (!live || (source !== 'all' && source !== 'server')) {
      setSseState('paused')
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
          setEntries((prev) => {
            if (prev.some((x) => x.service === entry.service && x.seq === entry.seq && x.ts_ms === entry.ts_ms)) {
              return prev
            }
            return [entry, ...prev].slice(0, 500)
          })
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
  }, [live, source, minLevel, requestId, keyword])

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

  const paged = usePagination(entries, {
    defaultPageSize: 20,
    pageSizeOptions: [20, 50, 100],
    resetDeps: [source, minLevel, requestId, keyword],
  })

  const exportJsonl = () => {
    const lines = entries.map((e) => JSON.stringify(e)).join('\n')
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
    triggerDownload(`omni-logs-${stamp}.jsonl`, lines, 'application/x-ndjson;charset=utf-8')
    notice(`已导出 ${entries.length} 条日志`, 'success')
  }

  return (
    <div className="stack">
      <section className="surface surface-tight">
        <div className="surface-head">
          <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <h2>系统日志 ({entries.length})</h2>
            <Badge
              tone={
                sseState === 'connected'
                  ? 'success'
                  : sseState === 'paused'
                    ? 'neutral'
                    : 'warning'
              }
            >
              <Radio />
              {sseState === 'connected' ? '实时' : sseState === 'paused' ? '已暂停' : '连接中'}
            </Badge>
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
              onClick={() => setLive((v) => !v)}
              title={live ? '暂停实时推送' : '恢复实时推送'}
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
            <button
              type="button"
              className="btn-sm"
              disabled={!entries.length}
              onClick={exportJsonl}
            >
              <FileDown />
              导出日志
            </button>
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

        <div className="toolbar" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <select
              aria-label="日志来源"
              value={source}
              onChange={(e) => setSource(e.target.value)}
              style={{ width: 'auto', minWidth: 120 }}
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

            <div className="tabs" role="tablist">
              {LEVEL_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  role="tab"
                  className="tab-btn"
                  aria-selected={minLevel === opt.value}
                  onClick={() => setMinLevel(opt.value)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <div className="search-box" style={{ minWidth: 165 }}>
              <input
                type="text"
                placeholder="Request ID (req-...)"
                aria-label="按 Request ID 筛选"
                value={requestId}
                onChange={(e) => setRequestId(e.target.value)}
              />
              {requestId && (
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="清除 Request ID"
                  onClick={() => setRequestId('')}
                >
                  <X />
                </button>
              )}
            </div>
            <div className="search-box">
              <Search />
              <input
                type="search"
                placeholder="关键词 / 模块名"
                aria-label="搜索日志"
                value={keyword}
                onChange={(e) => setKeyword(e.target.value)}
              />
            </div>
          </div>
        </div>

        <div
          className="list-row"
          style={{ background: 'var(--surface-2)', flexWrap: 'wrap', gap: 8 }}
        >
          <div className="row" style={{ gap: 6 }}>
            <SlidersHorizontal style={{ width: 14, height: 14, color: 'var(--ink-2)' }} />
            <small style={{ fontWeight: 500 }}>运行时日志级别</small>
            {levelInfo && <span className="mono-pill">{levelInfo.filter}</span>}
          </div>
          <div className="row" style={{ gap: 6, marginLeft: 'auto', flexWrap: 'wrap' }}>
            <select
              aria-label="切换运行时日志级别"
              value={directiveDraft}
              onChange={(e) => setDirectiveDraft(e.target.value)}
              style={{ width: 'auto', minWidth: 170 }}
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
                const res = await setLogLevel(directiveDraft, true)
                await fetchLevel()
                notice(
                  `已生效：${res.filter}${res.workers.length ? `（已同步 ${res.workers.length} 个 Worker）` : ''}`,
                  'success',
                )
              }}
            >
              应用到集群
            </Action>
          </div>
        </div>

        {warnings.length > 0 && (
          <div className="inline-alert" style={{ margin: '10px 14px 0' }}>
            <AlertTriangle />
            <span className="grow">{warnings.join(' · ')}</span>
          </div>
        )}

        {!entries.length ? (
          <Empty title={loading ? '正在加载日志…' : '暂无匹配的日志'} />
        ) : (
          <div>
            {paged.pageItems.map((entry) => {
              const key = `${entry.service}-${entry.ts_ms}-${entry.seq}`
              const hasFields = entry.fields && Object.keys(entry.fields).length > 0
              return (
                <details className="event-row" key={key}>
                  <summary className="event-summary">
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
                        title="点击按此 Request ID 串联过滤"
                        onClick={(ev) => {
                          ev.preventDefault()
                          ev.stopPropagation()
                          setRequestId(entry.request_id ?? '')
                          setMinLevel('debug')
                        }}
                      >
                        {entry.request_id}
                      </button>
                    )}
                    <span
                      className="mono"
                      style={{ fontSize: 11.5, color: 'var(--ink-3)', maxWidth: 180, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                      title={entry.target}
                    >
                      {entry.target}
                    </span>
                    <span
                      className="grow"
                      style={{
                        fontSize: 12.5,
                        color: 'var(--ink)',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                      title={entry.message}
                    >
                      {entry.message}
                    </span>
                    <small className="mono" title={entry.ts}>
                      {formatTimeShort(entry.ts)}
                    </small>
                    <ChevronRight className="event-chevron" />
                  </summary>
                  <div className="event-detail stack-sm">
                    <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        <small className="mono">{entry.ts}</small>
                        <span className="mono-pill">{entry.target}</span>
                        {entry.request_id && <CopyButton text={entry.request_id} label="复制 Request ID" />}
                      </div>
                      <CopyButton text={JSON.stringify(entry, null, 2)} label="复制 JSON" />
                    </div>
                    <div style={{ fontSize: 13, whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
                      {entry.message}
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
