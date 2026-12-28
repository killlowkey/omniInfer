// Regression tests for shared UI primitives in web/src/ui.tsx (PageHeader, StatusDot,
// MetricStrip, FilterBar, CollapsibleSection, Modal/Drawer overlay stack) and Pagination.tsx.
import { test, beforeEach, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import { setupDom } from './dom.mjs'

const dom = setupDom()
const { createElement: h } = await import('react')
const { createRoot } = await import('react-dom/client')
const { act } = await import('react')
const ui = await import('../src/ui.tsx')
const { Pagination, usePagination } = await import('../src/Pagination.tsx')

let container
let root

beforeEach(() => {
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  document.body.innerHTML = ''
})

function render(el) {
  act(() => {
    root.render(el)
  })
}

function click(el) {
  act(() => {
    el.dispatchEvent(new MouseEvent('click', { bubbles: true }))
  })
}

test('PageHeader renders title, optional description/status/actions/tabs only when provided', () => {
  render(h(ui.PageHeader, { title: '告警复核' }))
  assert.equal(container.querySelector('h1.page-header-title')?.textContent, '告警复核')
  assert.equal(container.querySelector('.page-header-desc'), null)
  assert.equal(container.querySelector('.page-header-actions'), null)
  assert.equal(container.querySelector('.page-header-tabs'), null)

  render(
    h(ui.PageHeader, {
      title: 'T',
      description: 'desc',
      status: h('span', { className: 'st' }, 'ok'),
      primaryAction: h('button', { id: 'p' }, 'P'),
      secondaryActions: h('button', { id: 's' }, 'S'),
      tabs: h('div', { id: 'tabs' }, 'tabs'),
    }),
  )
  assert.equal(container.querySelector('.page-header-desc')?.textContent, 'desc')
  assert.ok(container.querySelector('.page-header-title-row .st'))
  const actions = container.querySelector('.page-header-actions')
  assert.ok(actions)
  assert.deepEqual(
    Array.from(actions.children).map((c) => c.id),
    ['s', 'p'],
  )
  assert.equal(container.querySelector('.page-header-tabs')?.textContent, 'tabs')
})

test('StatusDot applies tone class and pulse only when requested', () => {
  render(h(ui.StatusDot, { label: '待处置', tone: 'warning', pulse: true, title: 'tip' }))
  const wrap = container.querySelector('.status-dot-wrap')
  assert.ok(wrap.classList.contains('is-warning'))
  assert.equal(wrap.getAttribute('title'), 'tip')
  const circle = wrap.querySelector('.status-dot-circle')
  assert.ok(circle.classList.contains('tone-warning'))
  assert.ok(circle.classList.contains('is-pulse'))

  render(h(ui.StatusDot, { label: '静默' }))
  const wrap2 = container.querySelector('.status-dot-wrap')
  assert.ok(wrap2.classList.contains('is-neutral'))
  assert.ok(!wrap2.querySelector('.status-dot-circle').classList.contains('is-pulse'))
})

test('MetricStrip renders static/href/button cells and honors active/tone', () => {
  let clicked = 0
  render(
    h(ui.MetricStrip, {
      ariaLabel: '统计',
      items: [
        { key: 'a', label: 'A', value: 1, unit: '条', tone: 'success', sub: 'sub' },
        { key: 'b', label: 'B', value: 2, href: '#x' },
        { key: 'c', label: 'C', value: 3, onClick: () => clicked++, active: true },
      ],
    }),
  )
  const section = container.querySelector('section.metric-strip')
  assert.equal(section.getAttribute('aria-label'), '统计')
  const cells = Array.from(container.querySelectorAll('.metric-cell'))
  assert.equal(cells.length, 3)

  assert.ok(cells[0].querySelector('.metric-cell-val').classList.contains('tone-success'))
  assert.equal(cells[0].querySelector('.metric-cell-unit').textContent, '条')
  assert.equal(cells[0].querySelector('.metric-cell-sub').textContent, 'sub')
  assert.ok(!cells[0].classList.contains('is-interactive'))

  assert.equal(cells[1].tagName, 'A')
  assert.equal(cells[1].getAttribute('href'), '#x')
  assert.ok(cells[1].classList.contains('is-interactive'))

  assert.equal(cells[2].tagName, 'BUTTON')
  assert.equal(cells[2].getAttribute('aria-pressed'), 'true')
  assert.ok(cells[2].classList.contains('is-active'))
  click(cells[2])
  assert.equal(clicked, 1)
})

test('FilterBar renders left/right slots conditionally and trims class names', () => {
  render(h(ui.FilterBar, { className: '  custom  ' }))
  const bar = container.querySelector('.filter-bar')
  assert.ok(bar.classList.contains('filter-bar'))
  assert.ok(bar.classList.contains('custom'))
  assert.equal(bar.className, bar.className.trim())
  assert.equal(container.querySelector('.filter-bar-left'), null)
  assert.equal(container.querySelector('.filter-bar-right'), null)

  render(h(ui.FilterBar, { left: h('span', null, 'L'), right: h('span', null, 'R') }))
  assert.equal(container.querySelector('.filter-bar-left')?.textContent, 'L')
  assert.equal(container.querySelector('.filter-bar-right')?.textContent, 'R')
})

test('CollapsibleSection uncontrolled toggle, defaultOpen, controlled mode and summary title', () => {
  const seen = []
  render(
    h(
      ui.CollapsibleSection,
      {
        title: '详情',
        summary: '摘要',
        defaultOpen: true,
        onToggle: (v) => seen.push(v),
      },
      h('div', { className: 'inner' }, 'body'),
    ),
  )
  let trigger = container.querySelector('.collapsible-trigger')
  assert.equal(trigger.getAttribute('aria-expanded'), 'true')
  assert.ok(container.querySelector('.collapsible-body .inner'))
  assert.equal(container.querySelector('.collapsible-summary').getAttribute('title'), '摘要')

  click(trigger)
  assert.equal(trigger.getAttribute('aria-expanded'), 'false')
  assert.equal(container.querySelector('.collapsible-body'), null)
  assert.deepEqual(seen, [false])

  // Controlled: open prop wins over internal state; toggling only fires onToggle.
  render(
    h(
      ui.CollapsibleSection,
      { title: '受控', open: false, onToggle: (v) => seen.push(v) },
      h('span', { className: 'inner' }, 'hidden'),
    ),
  )
  trigger = container.querySelector('.collapsible-trigger')
  assert.equal(trigger.getAttribute('aria-expanded'), 'false')
  assert.equal(container.querySelector('.collapsible-body'), null)
  click(trigger)
  assert.equal(container.querySelector('.collapsible-body'), null)
  assert.deepEqual(seen, [false, true])
})

test('CollapsibleSection non-string summary omits title attribute', () => {
  render(
    h(
      ui.CollapsibleSection,
      { title: 'X', summary: h('em', null, 'rich'), defaultOpen: false },
      h('span', null, 'c'),
    ),
  )
  assert.equal(container.querySelector('.collapsible-summary').getAttribute('title'), null)
  assert.equal(container.querySelector('.collapsible-body'), null)
})

test('hasOpenOverlay reflects mounted Drawer/Modal and Escape closes top-most only', () => {
  assert.equal(ui.hasOpenOverlay(), false)
  const closed = []
  render(
    h(
      'div',
      null,
      h(ui.Drawer, { title: '抽屉', close: () => closed.push('drawer') }, h('span', null, 'd')),
    ),
  )
  assert.equal(ui.hasOpenOverlay(), true)
  act(() => {
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
  })
  assert.deepEqual(closed, ['drawer'])
})

test('usePagination clamps out-of-range page, resets on resetDeps change and pageSize switch', () => {
  let api
  function Harness({ items, resetDeps, pageSizeOptions }) {
    api = usePagination(items, { defaultPageSize: 10, resetDeps, pageSizeOptions })
    return h('div', null, `${api.page}/${api.totalPages}:${api.pageItems.length}`)
  }
  const items = (n) => Array.from({ length: n }, (_, i) => i + 1)

  render(h(Harness, { items: items(25), resetDeps: ['a'] }))
  assert.equal(api.page, 1)
  assert.equal(api.totalPages, 3)

  act(() => api.setPage(3))
  assert.equal(api.page, 3)
  assert.equal(api.pageItems.length, 5)

  // Shrink list: page 3 becomes out of range and must clamp to new last page
  render(h(Harness, { items: items(12), resetDeps: ['a'] }))
  assert.equal(api.page, 2)
  assert.equal(api.totalPages, 2)
  assert.equal(api.pageItems.length, 2)

  // resetDeps identity change resets to page 1
  act(() => api.setPage(2))
  render(h(Harness, { items: items(12), resetDeps: ['b'] }))
  assert.equal(api.page, 1)

  // pageSize not present in new options falls back to defaultPageSize
  render(h(Harness, { items: items(12), resetDeps: ['b'], pageSizeOptions: [20, 50] }))
  assert.equal(api.pageSize, 10)
  assert.equal(api.page, 1)

  // setPageSize resets page to 1
  act(() => api.setPage(2))
  act(() => api.setPageSize(20))
  assert.equal(api.page, 1)
  assert.equal(api.pageSize, 20)
  assert.equal(api.totalPages, 1)
})

test('Pagination hides entirely for zero items and shows quiet count for single small page', () => {
  render(h(Pagination, { page: 1, pageSize: 10, total: 0, onPageChange: () => {} }))
  assert.equal(container.querySelector('.pager-bar'), null)
  assert.equal(container.querySelector('.pager-quiet'), null)

  render(h(Pagination, { page: 1, pageSize: 10, total: 7, onPageChange: () => {}, label: '告警' }))
  assert.equal(container.querySelector('.pager-bar'), null)
  const quiet = container.querySelector('.pager-quiet')
  assert.ok(quiet)
  assert.equal(quiet.getAttribute('aria-label'), '告警统计')
  assert.match(quiet.textContent, /共\s*7\s*条/)
})

test('Pagination full bar: range labels, page navigation and clamping', () => {
  const calls = []
  const scrollTarget = document.createElement('div')
  document.body.appendChild(scrollTarget)
  scrollTarget.scrollIntoView = () => {
    scrollTarget.dataset.scrolled = String(Number(scrollTarget.dataset.scrolled || 0) + 1)
  }

  render(
    h(Pagination, {
      page: 3,
      pageSize: 10,
      total: 45,
      onPageChange: (p) => calls.push(p),
      scrollTargetRef: { current: scrollTarget },
      label: '告警记录',
    }),
  )
  const nav = container.querySelector('nav.pager-bar')
  assert.equal(nav.getAttribute('aria-label'), '告警记录分页')
  const info = container.querySelector('.pager-info').textContent
  assert.match(info, /21–30/)
  assert.match(info, /共\s*45/)

  // Ellipsis form for 5 pages at current=3: 1 2 3 4 5 (no ellipsis needed for totalPages<=7)
  const nums = Array.from(container.querySelectorAll('.pager-num')).map((b) => b.textContent)
  assert.deepEqual(nums, ['1', '2', '3', '4', '5'])
  assert.equal(container.querySelector('.pager-num.active').textContent, '3')

  click(container.querySelector('.pager-num[aria-current="page"]'))
  assert.deepEqual(calls, [], 'clicking current page is a no-op')

  const [prev, next] = container.querySelectorAll('.pager-nav')
  click(next)
  assert.deepEqual(calls, [4])
  click(prev)
  assert.deepEqual(calls, [4, 2])
  assert.equal(scrollTarget.dataset.scrolled, '2')
})

test('Pagination: out-of-range page prop is clamped in display and prev/next disabled at edges', () => {
  const calls = []
  render(
    h(Pagination, { page: 99, pageSize: 10, total: 25, onPageChange: (p) => calls.push(p) }),
  )
  const navs = container.querySelectorAll('.pager-nav')
  assert.equal(navs[1].disabled, true, 'next disabled on last page')
  assert.equal(navs[0].disabled, false)
  const info = container.querySelector('.pager-info').textContent
  assert.match(info, /21–25/)
  click(navs[0])
  assert.deepEqual(calls, [2])

  render(h(Pagination, { page: 0, pageSize: 10, total: 25, onPageChange: (p) => calls.push(p) }))
  const navs2 = container.querySelectorAll('.pager-nav')
  assert.equal(navs2[0].disabled, true, 'prev disabled on first page')
  assert.match(container.querySelector('.pager-info').textContent, /1–10/)
})

test('Pagination: ellipsis layout for many pages and jump form validation', () => {
  const calls = []
  render(
    h(Pagination, {
      page: 1,
      pageSize: 10,
      total: 200,
      onPageChange: (p) => calls.push(p),
      pageSizeOptions: [10, 20, 50],
    }),
  )
  const nums = Array.from(container.querySelectorAll('.pager-num')).map((b) => b.textContent)
  assert.deepEqual(nums, ['1', '2', '20'])
  assert.equal(container.querySelectorAll('.pager-ellipsis').length, 1)

  const form = container.querySelector('form.pager-jump')
  const input = form.querySelector('input')
  const setValue = (v) => {
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set
    act(() => {
      setter.call(input, v)
      input.dispatchEvent(new Event('input', { bubbles: true }))
    })
  }
  const submit = () =>
    act(() => {
      form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }))
    })

  setValue('999')
  submit()
  assert.deepEqual(calls, [])
  assert.match(container.querySelector('.pager-jump-hint').textContent, /1–20/)

  setValue('12')
  submit()
  assert.deepEqual(calls, [12])
  assert.equal(container.querySelector('.pager-jump-hint'), null)
})

test('Pagination: page size change callback and custom pageSize injected into options', () => {
  const sizeCalls = []
  render(
    h(Pagination, {
      page: 1,
      pageSize: 12,
      total: 30,
      onPageChange: () => {},
      onPageSizeChange: (n) => sizeCalls.push(n),
      pageSizeOptions: [10, 20],
    }),
  )
  const select = container.querySelector('select.pager-size')
  const values = Array.from(select.options).map((o) => o.value)
  assert.deepEqual(values, ['10', '12', '20'], 'current pageSize merged and sorted')
  const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set
  act(() => {
    setter.call(select, '20')
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
  assert.deepEqual(sizeCalls, [20])
})

test('modelSupportsVision & isExplicitVisionModel unify capability rules', async () => {
  const { modelSupportsVision, isExplicitVisionModel } = await import('../src/api.ts')
  assert.equal(modelSupportsVision({ id: 'v', name: 'V', engine: 'ollama', type: 'vlm' }), true)
  assert.equal(modelSupportsVision({ id: 'l', name: 'L', engine: 'ollama', type: 'llm' }), false)
  assert.equal(modelSupportsVision({ id: 'demo', name: 'D', engine: 'mock', type: 'llm' }), true)
  assert.equal(modelSupportsVision({ id: 'lv', name: 'LV', engine: 'local_vision', type: 'vlm' }), true)
  assert.equal(modelSupportsVision({ id: 'e', name: 'E', engine: 'openai', type: 'embedding' }), false)
  assert.equal(modelSupportsVision({ id: 'c', name: 'C', engine: 'onnx', type: 'cv' }), false)
  assert.equal(
    modelSupportsVision({ id: 'x', name: 'X', engine: 'ollama', type: 'llm', supports_vision: true }),
    true,
  )
  assert.equal(
    modelSupportsVision({ id: 'x', name: 'X', engine: 'ollama', type: 'vlm', supports_vision: false }),
    false,
  )
  assert.equal(
    modelSupportsVision({ id: 'x', name: 'X', engine: 'ollama', type: 'llm', capabilities: ['vision'] }),
    true,
  )
  assert.equal(
    modelSupportsVision({ id: 'x', name: 'X', engine: 'ollama', type: 'vlm', capabilities: ['text'] }),
    false,
  )
  assert.equal(
    modelSupportsVision({ id: 'u1', name: 'U1', engine: 'ollama', model: 'qwen3-vl:8b' }),
    true,
  )
  assert.equal(
    modelSupportsVision({ id: 'u2', name: 'U2', engine: 'ollama', model: 'qwen2.5:14b-instruct' }),
    false,
  )
  assert.equal(
    modelSupportsVision({ id: 'u3', name: 'U3', engine: 'openai', model: 'custom-endpoint' }),
    true,
  )
  assert.equal(
    isExplicitVisionModel({ id: 'u3', name: 'U3', engine: 'openai', model: 'custom-endpoint' }),
    false,
  )
  assert.equal(
    isExplicitVisionModel({ id: 'demo', name: 'D', engine: 'mock', type: 'llm' }),
    false,
  )
})

test('resolveRunSource handles empty pipeline_id self-contained streams and normal pipelines', async () => {
  const { resolveRunSource } = await import('../src/Overview.tsx')
  const pipelines = [{ id: 'security', name: '安防复核流程', nodes: [], edges: [] }]
  const streams = [
    { id: 'gb-cam-1', name: '大厅东门摄像头', url: 'rtsp://x', fps: 2, threshold: 0.35, cooldown: 15, diff: 0.02 },
  ]
  const selfContained = resolveRunSource(
    { id: 'r1', created: 1, pipeline_id: '', stream_id: 'gb-cam-1', error: '502' },
    pipelines,
    streams,
  )
  assert.equal(selfContained.title, '大厅东门摄像头')
  assert.equal(selfContained.sourceType, 'stream')
  assert.equal(selfContained.sourceLabel, '视频流')
  assert.equal(selfContained.sourceId, 'gb-cam-1')

  const unknownStream = resolveRunSource(
    { id: 'r2', created: 1, pipeline_id: '', stream_id: 'deleted-cam', error: '502' },
    pipelines,
    streams,
  )
  assert.equal(unknownStream.title, 'deleted-cam')
  assert.equal(unknownStream.sourceType, 'stream')

  const normalPipe = resolveRunSource(
    { id: 'r3', created: 1, pipeline_id: 'security', result: { pipeline_id: 'security' } },
    pipelines,
    streams,
  )
  assert.equal(normalPipe.title, '安防复核流程')
  assert.equal(normalPipe.sourceType, 'pipeline')
  assert.equal(normalPipe.sourceLabel, '流程')

  const emptyAll = resolveRunSource({ id: 'r4', created: 1, pipeline_id: '' }, pipelines, streams)
  assert.equal(emptyAll.title, '未知来源')
  assert.equal(emptyAll.sourceType, 'unknown')
})
