import { useEffect, useMemo, useState } from 'react'
import { createPortal } from 'react-dom'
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

  const resetDeps = options?.resetDeps
  const resetKey = resetDeps ? JSON.stringify(resetDeps) : ''

  useEffect(() => {
    setPage(1)
  }, [resetKey])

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

function buildPageNumbers(current: number, totalPages: number): (number | 'ellipsis-l' | 'ellipsis-r')[] {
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
}: {
  page: number
  pageSize: number
  total: number
  onPageChange: (page: number) => void
  onPageSizeChange?: (pageSize: number) => void
  pageSizeOptions?: number[]
  unit?: string
  label?: string
}) {
  const totalPages = Math.max(1, Math.ceil(total / pageSize))
  const safePage = Math.min(Math.max(1, page), totalPages)
  const [jumpDraft, setJumpDraft] = useState('')

  const startIndex = total === 0 ? 0 : (safePage - 1) * pageSize + 1
  const endIndex = Math.min(total, safePage * pageSize)
  const pageNumbers = useMemo(() => buildPageNumbers(safePage, totalPages), [safePage, totalPages])

  function goTo(next: number) {
    const clamped = Math.min(Math.max(1, next), totalPages)
    if (clamped === safePage) return
    onPageChange(clamped)
    if (window.scrollY > 120) {
      window.scrollTo({ top: 0, behavior: 'smooth' })
    }
  }

  function submitJump() {
    const parsed = Number.parseInt(jumpDraft.trim(), 10)
    setJumpDraft('')
    if (!Number.isFinite(parsed)) return
    goTo(parsed)
  }

  const sizeOptions = pageSizeOptions.includes(pageSize)
    ? pageSizeOptions
    : [...pageSizeOptions, pageSize].sort((a, b) => a - b)

  const bar = (
    <nav className="pager-bar" aria-label={label ? `${label}分页` : '分页导航'}>
      <div className="pager-inner">
        <div className="pager-info">
          {label && <span className="pager-label">{label}</span>}
          <span>
            共 <strong>{total.toLocaleString()}</strong> {unit}
          </span>
          {total > 0 && (
            <span className="pager-range hide-sm">
              第 {startIndex.toLocaleString()}–{endIndex.toLocaleString()} {unit}
            </span>
          )}
        </div>

        <div className="pager-controls">
          {onPageSizeChange && (
            <select
              className="pager-size"
              aria-label="每页条数"
              value={pageSize}
              onChange={(e) => {
                onPageSizeChange(Number(e.target.value))
                if (window.scrollY > 120) {
                  window.scrollTo({ top: 0, behavior: 'smooth' })
                }
              }}
            >
              {sizeOptions.map((n) => (
                <option key={n} value={n}>
                  {n} {unit}/页
                </option>
              ))}
            </select>
          )}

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

            <span className="pager-mobile-indicator">
              {safePage.toLocaleString()} / {totalPages.toLocaleString()}
            </span>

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

          {totalPages > 5 && (
            <form
              className="pager-jump hide-sm"
              onSubmit={(e) => {
                e.preventDefault()
                submitJump()
              }}
            >
              <span>跳至</span>
              <input
                type="number"
                min={1}
                max={totalPages}
                inputMode="numeric"
                aria-label="跳转页码"
                value={jumpDraft}
                placeholder={String(safePage)}
                onChange={(e) => setJumpDraft(e.target.value)}
                onBlur={submitJump}
              />
              <span>页</span>
            </form>
          )}
        </div>
      </div>
    </nav>
  )

  return (
    <>
      <div className="pager-spacer" aria-hidden="true" />
      {typeof document !== 'undefined' ? createPortal(bar, document.body) : null}
    </>
  )
}
