import { useEffect, useMemo, useRef, useState, type RefObject } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'

const DEFAULT_PAGE_SIZES = [10, 20, 50, 100]

export function usePagination<T>(
  items: readonly T[],
  options?: {
    defaultPageSize?: number
    pageSizeOptions?: number[]
    resetDeps?: readonly unknown[]
  },
) {
  const defaultPageSize = options?.defaultPageSize ?? 10
  const pageSizeOptions = options?.pageSizeOptions ?? DEFAULT_PAGE_SIZES
  const [page, setPage] = useState(1)
  const [pageSize, setPageSizeState] = useState(defaultPageSize)

  const prevResetDeps = useRef<readonly unknown[] | undefined>(options?.resetDeps)
  useEffect(() => {
    const next = options?.resetDeps
    const prev = prevResetDeps.current
    if (!next || !prev) {
      prevResetDeps.current = next
      return
    }
    const changed =
      next.length !== prev.length || next.some((v, idx) => !Object.is(v, prev[idx]))
    if (changed) {
      prevResetDeps.current = next
      setPage(1)
    }
  })

  // Align pageSize cleanly if pageSizeOptions switches (e.g. grid 12 -> list 10)
  const optionsSig = pageSizeOptions.join(',')
  useEffect(() => {
    if (!pageSizeOptions.includes(pageSize)) {
      setPageSizeState(defaultPageSize)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [optionsSig, defaultPageSize])

  const total = items.length
  const totalPages = Math.max(1, Math.ceil(total / pageSize))
  const safePage = Math.min(Math.max(1, page), totalPages)

  useEffect(() => {
    if (page !== safePage) setPage(safePage)
  }, [page, safePage])

  const pageItems = useMemo(() => {
    const start = (safePage - 1) * pageSize
    return items.slice(start, start + pageSize)
  }, [items, safePage, pageSize])

  function setPageSize(nextSize: number) {
    setPageSizeState(nextSize)
    setPage(1)
  }

  return {
    page: safePage,
    pageSize,
    total,
    totalPages,
    pageItems,
    setPage,
    setPageSize,
    pageSizeOptions,
  }
}

function buildPageNumbers(
  current: number,
  totalPages: number,
): (number | 'ellipsis-l' | 'ellipsis-r')[] {
  if (totalPages <= 7) {
    return Array.from({ length: totalPages }, (_, i) => i + 1)
  }
  const pages: (number | 'ellipsis-l' | 'ellipsis-r')[] = [1]
  const start = Math.max(2, current - 1)
  const end = Math.min(totalPages - 1, current + 1)

  if (start > 2) pages.push('ellipsis-l')
  for (let p = start; p <= end; p++) pages.push(p)
  if (end < totalPages - 1) pages.push('ellipsis-r')
  pages.push(totalPages)
  return pages
}

export function Pagination({
  page,
  pageSize,
  total,
  onPageChange,
  onPageSizeChange,
  pageSizeOptions = DEFAULT_PAGE_SIZES,
  unit = '条',
  label,
  scrollTargetRef,
  compact = false,
}: {
  page: number
  pageSize: number
  total: number
  onPageChange: (page: number) => void
  onPageSizeChange?: (pageSize: number) => void
  pageSizeOptions?: number[]
  unit?: string
  label?: string
  scrollTargetRef?: RefObject<HTMLElement | null>
  compact?: boolean
}) {
  const totalPages = Math.max(1, Math.ceil(total / pageSize))
  const safePage = Math.min(Math.max(1, page), totalPages)
  const [jumpDraft, setJumpDraft] = useState('')
  const [jumpHint, setJumpHint] = useState('')

  const pageNumbers = useMemo(() => buildPageNumbers(safePage, totalPages), [safePage, totalPages])

  // Do not render an empty pagination bar when there are no items at all
  if (total <= 0) return null

  const minOption = Math.min(...pageSizeOptions, pageSize)
  const startIdx = (safePage - 1) * pageSize + 1
  const endIdx = Math.min(total, safePage * pageSize)

  function scrollAfterChange() {
    const el = scrollTargetRef?.current
    if (!el) return
    if (!el.style.scrollMarginTop && getComputedStyle(el).scrollMarginTop === '0px') {
      el.style.scrollMarginTop = 'calc(var(--topbar, 54px) + 12px)'
    }
    el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  function goTo(next: number) {
    const clamped = Math.min(Math.max(1, next), totalPages)
    if (clamped === safePage) return
    onPageChange(clamped)
    scrollAfterChange()
  }

  function submitJump() {
    const raw = jumpDraft.trim()
    if (!raw) return
    const parsed = Number.parseInt(raw, 10)
    if (!Number.isFinite(parsed) || parsed < 1 || parsed > totalPages) {
      setJumpHint(`请输入 1–${totalPages}`)
      return
    }
    setJumpHint('')
    setJumpDraft('')
    goTo(parsed)
  }

  const sizeOptions = pageSizeOptions.includes(pageSize)
    ? pageSizeOptions
    : [...pageSizeOptions, pageSize].sort((a, b) => a - b)

  // Single-page small list: show a quiet inline count only
  if (totalPages === 1 && total <= minOption) {
    return (
      <div className="pager-quiet" aria-label={label ? `${label}统计` : '数据统计'}>
        共 <strong>{total.toLocaleString()}</strong> {unit}
      </div>
    )
  }

  return (
    <nav
      className={`pager-bar pager-inline ${compact ? 'pager-compact' : ''}`}
      aria-label={label ? `${label}分页` : '分页导航'}
    >
      <div className="pager-inner">
        <div className="pager-info">
          <span>
            第 <strong>{startIdx.toLocaleString()}–{endIdx.toLocaleString()}</strong> {unit}，共{' '}
            <strong>{total.toLocaleString()}</strong> {unit}
          </span>
        </div>

        <div className="pager-controls">
          {onPageSizeChange && (
            <select
              className="pager-size"
              aria-label="每页条数"
              value={pageSize}
              onChange={(e) => {
                onPageSizeChange(Number(e.target.value))
                scrollAfterChange()
              }}
            >
              {sizeOptions.map((n) => (
                <option key={n} value={n}>
                  {n} {unit}/页
                </option>
              ))}
            </select>
          )}

          {totalPages > 1 && (
            <div className="pager-pages">
              <button
                type="button"
                className="btn-sm pager-nav"
                disabled={safePage <= 1}
                aria-label="上一页"
                onClick={() => goTo(safePage - 1)}
              >
                <ChevronLeft />
                <span className="hide-sm">上一页</span>
              </button>

              <div className="pager-nums hide-sm">
                {pageNumbers.map((item) =>
                  typeof item === 'number' ? (
                    <button
                      key={item}
                      type="button"
                      className={`btn-sm pager-num ${item === safePage ? 'active' : ''}`}
                      aria-current={item === safePage ? 'page' : undefined}
                      onClick={() => goTo(item)}
                    >
                      {item.toLocaleString()}
                    </button>
                  ) : (
                    <span key={item} className="pager-ellipsis" aria-hidden="true">
                      …
                    </span>
                  ),
                )}
              </div>

              <label className="pager-mobile-select" aria-label="选择页码">
                <select
                  value={safePage}
                  onChange={(e) => goTo(Number(e.target.value))}
                >
                  {Array.from({ length: Math.min(totalPages, 200) }, (_, i) => i + 1).map((n) => (
                    <option key={n} value={n}>
                      {n} / {totalPages}
                    </option>
                  ))}
                </select>
              </label>

              <button
                type="button"
                className="btn-sm pager-nav"
                disabled={safePage >= totalPages}
                aria-label="下一页"
                onClick={() => goTo(safePage + 1)}
              >
                <span className="hide-sm">下一页</span>
                <ChevronRight />
              </button>
            </div>
          )}

          {totalPages > 3 && (
            <form
              className="pager-jump hide-sm"
              onSubmit={(e) => {
                e.preventDefault()
                submitJump()
              }}
            >
              <span>跳至</span>
              <input
                type="text"
                inputMode="numeric"
                aria-label="跳转页码"
                value={jumpDraft}
                placeholder={String(safePage)}
                onChange={(e) => {
                  setJumpDraft(e.target.value.replace(/[^\d]/g, ''))
                  if (jumpHint) setJumpHint('')
                }}
              />
              <button type="submit" className="btn-sm" disabled={!jumpDraft.trim()}>
                跳转
              </button>
              {jumpHint && <span className="pager-jump-hint">{jumpHint}</span>}
            </form>
          )}
        </div>
      </div>
    </nav>
  )
}
