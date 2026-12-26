// Regression tests for web/src/AlertsPanel.tsx: list/stats decoupling, request-generation
// guards for single triage / batch triage / deep-link lookup, and selection binding.
import { test, beforeEach, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import { setupDom, jsonResponse, errorResponse, deferred, flush } from './dom.mjs'

setupDom()
const React = await import('react')
const { createElement: h, act } = React
const { createRoot } = await import('react-dom/client')
const { Console } = await import('../src/ui.tsx')
const { default: AlertsPanel } = await import('../src/AlertsPanel.tsx')

const STATS = {
  screened: 10,
  vlm_reviewed: 4,
  vlm_filtered: 2,
  confirmed: 1,
  direct_confirmed: 1,
  rule_filtered: 1,
  false_positive_reduction_rate: 50,
  avg_vlm_latency_ms: 120,
  vlm_tokens_total: 1000,
  pending: 2,
  human_confirmed: 0,
  human_false_positive: 0,
  human_ignored: 0,
  feedback_samples: 0,
  negative_memories: 0,
  by_stream: {},
  by_risk: {},
}

function alert(id, overrides = {}) {
  return {
    id,
    run_id: 'run-' + id,
    pipeline_id: 'p1',
    stream_id: 's1',
    stream_name: '点位A',
    created: 1700000000,
    triage_result: 'confirmed',
    status: 'pending',
    risk_level: 'high',
    small_model: { score: 0.9, detections: [], detection_count: 0 },
    ...overrides,
  }
}

let container
let root
let fetchMock
let confirmCalls
let notices

function setFetch(handler) {
  globalThis.fetch = async (input, init = {}) => {
    const url = typeof input === 'string' ? input : input.url
    const method = (init.method || 'GET').toUpperCase()
    return handler(url, method, init)
  }
}

beforeEach(() => {
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
  confirmCalls = []
  notices = []
  window.location.hash = ''
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  document.body.innerHTML = ''
  window.location.hash = ''
})

async function renderPanel({ confirmResult = true } = {}) {
  const ctx = {
    data: { streams: [{ id: 's1', name: '点位A' }] },
    refresh: () => {},
    notice: (message, tone) => notices.push({ message, tone }),
    live: 'connected',
    navigate: () => {},
    theme: 'light',
    setTheme: () => {},
    openSpotlight: () => {},
    confirm: async (opts) => {
      confirmCalls.push(opts)
      return typeof confirmResult === 'function' ? confirmResult(opts) : confirmResult
    },
    registerUnsavedGuard: () => () => {},
  }
  await act(async () => {
    root.render(h(Console.Provider, { value: ctx }, h(AlertsPanel)))
  })
  await act(async () => {
    await flush(6)
  })
}

function text(el) {
  return el?.textContent ?? ''
}

function byText(selector, needle, scope = document) {
  return Array.from(scope.querySelectorAll(selector)).find((el) =>
    text(el).includes(needle),
  )
}

function setSelect(el, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set
  act(() => {
    setter.call(el, value)
    el.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

function click(el) {
  assert.ok(el, 'expected element to click')
  act(() => {
    el.dispatchEvent(new MouseEvent('click', { bubbles: true }))
  })
}

test('empty alert history and high-risk filters show distinct, reversible states', async () => {
  setFetch(async (url) => {
    if (url.startsWith('/api/v1/alerts/stats')) {
      return jsonResponse(Object.fromEntries(
        Object.entries(STATS).map(([key, value]) => [key, typeof value === 'number' ? 0 : value]),
      ))
    }
    return jsonResponse({ items: [], total: 0, page: 1, page_size: 12 })
  })
  await renderPanel()
  assert.match(text(document.querySelector('.page-header')), /暂无告警/)
  assert.ok(document.querySelector('[role="search"] input[aria-label="告警搜索词"]'))
  const status = document.querySelector('select[aria-label="按处置状态筛选"]')
  const conclusion = document.querySelector('select[aria-label="按 AI 结论筛选"]')
  click(byText('button', '高危待复核'))
  await act(async () => { await flush(6) })
  assert.equal(status.value, 'pending')
  assert.equal(conclusion.value, 'confirmed')
  assert.equal(text(status.selectedOptions[0]), '待人工处置')
  assert.equal(text(conclusion.selectedOptions[0]), 'VLM 确认真警')

  click(byText('button', '重置筛选条件'))
  await act(async () => { await flush(6) })
  assert.equal(text(status.selectedOptions[0]), '全部状态')
  assert.equal(text(conclusion.selectedOptions[0]), '全部 AI 结论')
})

test('stats 500 does not block list; retry stats recovers without touching list', async () => {
  let statsCalls = 0
  let listCalls = 0
  setFetch(async (url) => {
    if (url.startsWith('/api/v1/alerts/stats')) {
      statsCalls += 1
      return statsCalls === 1 ? errorResponse(500, 'stats boom') : jsonResponse(STATS)
    }
    if (url.startsWith('/api/v1/alerts')) {
      listCalls += 1
      return jsonResponse({ items: [alert('a1'), alert('a2')], total: 2, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  // List renders even though stats failed
  assert.equal(document.querySelectorAll('.alert-card').length, 2)
  const banner = document.querySelector('.inline-alert')
  assert.ok(banner)
  assert.match(text(banner), /告警统计获取失败/)
  assert.equal(listCalls, 1)

  click(byText('button', '重试统计', banner))
  await act(async () => {
    await flush(6)
  })
  assert.equal(statsCalls, 2)
  assert.equal(listCalls, 1, 'retry stats must not refetch list')
  assert.equal(document.querySelector('.inline-alert'), null)
  assert.equal(document.querySelectorAll('.alert-card').length, 2)
})

test('list failure clears previous items and keeps stats; retry list recovers', async () => {
  let listCalls = 0
  setFetch(async (url) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.startsWith('/api/v1/alerts')) {
      listCalls += 1
      if (listCalls === 1) {
        return jsonResponse({ items: [alert('a1'), alert('a2')], total: 2, page: 1, page_size: 12 })
      }
      if (listCalls === 2) return errorResponse(500, 'list boom')
      return jsonResponse({ items: [alert('a3')], total: 1, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  assert.equal(document.querySelectorAll('.alert-card').length, 2)

  // Trigger a refresh of the list that fails
  click(byText('button', '刷新'))
  await act(async () => {
    await flush(6)
  })
  assert.equal(listCalls, 2)
  const banner = document.querySelector('.inline-alert')
  assert.match(text(banner), /告警列表加载失败：list boom/)
  // Old cards must be gone, and stats still visible
  assert.equal(document.querySelectorAll('.alert-card').length, 0)
  assert.ok(document.querySelector('.metric-strip'))

  click(byText('button', '重试列表', banner))
  await act(async () => {
    await flush(6)
  })
  assert.equal(listCalls, 3)
  assert.equal(document.querySelectorAll('.alert-card').length, 1)
  assert.equal(document.querySelector('.inline-alert'), null)
})

test('stale list response is ignored when a newer query generation exists', async () => {
  const first = deferred()
  const second = deferred()
  let listCalls = 0
  setFetch(async (url) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.startsWith('/api/v1/alerts')) {
      listCalls += 1
      if (listCalls === 1) return first.promise
      return second.promise
    }
    return jsonResponse({})
  })

  await renderPanel()
  const statusSelect = document.querySelector('select[aria-label="按处置状态筛选"]')
  setSelect(statusSelect, 'pending')
  await act(async () => {
    await flush(2)
  })
  assert.equal(listCalls, 2)

  // Newer request resolves first
  await act(async () => {
    second.resolve(
      jsonResponse({ items: [alert('new', { stream_name: 'NEW-MARK' })], total: 1, page: 1, page_size: 12 }),
    )
    await flush(6)
  })
  assert.equal(document.querySelectorAll('.alert-card').length, 1)
  assert.match(text(document.querySelector('.alert-card')), /NEW-MARK/)

  // Older request resolves late and must be dropped
  await act(async () => {
    first.resolve(
      jsonResponse({ items: [alert('stale', { stream_name: 'STALE-MARK' })], total: 1, page: 1, page_size: 12 }),
    )
    await flush(6)
  })
  assert.equal(document.querySelectorAll('.alert-card').length, 1)
  assert.match(text(document.querySelector('.alert-card')), /NEW-MARK/)
})

test('single triage from drawer: stale response after closing drawer must not reopen or mutate', async () => {
  const triage = deferred()
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.includes('/triage') && method === 'POST') return triage.promise
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items: [alert('a1'), alert('a2')], total: 2, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  click(byText('button', '核查', document.querySelector('.alert-card')))
  let drawer = document.querySelector('.drawer-panel')
  assert.ok(drawer, 'drawer should open')
  assert.match(text(drawer), /告警 ID：a1/)

  click(byText('button', '确认真警 (1)', drawer))
  await act(async () => {
    await flush(2)
  })
  // Close drawer before triage response returns
  click(drawer.querySelector('button[aria-label="关闭"]'))
  assert.equal(document.querySelector('.drawer-panel'), null)

  await act(async () => {
    triage.resolve(jsonResponse(alert('a1', { status: 'confirmed' })))
    await flush(6)
  })
  assert.equal(document.querySelector('.drawer-panel'), null, 'stale triage must not reopen drawer')
})

test('single triage from drawer advances to next alert in same list generation', async () => {
  let items = [alert('a1'), alert('a2')]
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.includes('/triage') && method === 'POST') {
      return jsonResponse(alert('a1', { status: 'confirmed' }))
    }
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items, total: items.length, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  click(byText('button', '核查', document.querySelector('.alert-card')))
  let drawer = document.querySelector('.drawer-panel')
  assert.match(text(drawer), /告警 ID：a1/)

  click(byText('button', '确认真警 (1)', drawer))
  await act(async () => {
    await flush(6)
  })
  drawer = document.querySelector('.drawer-panel')
  assert.ok(drawer)
  assert.match(text(drawer), /告警 ID：a2/, 'drawer auto-advances to next alert')
})

test('single triage stale after filter change: no list mutation in new generation', async () => {
  const triage = deferred()
  let listCalls = 0
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.includes('/triage') && method === 'POST') return triage.promise
    if (url.startsWith('/api/v1/alerts')) {
      listCalls += 1
      if (listCalls === 1) {
        return jsonResponse({ items: [alert('a1'), alert('a2')], total: 2, page: 1, page_size: 12 })
      }
      return jsonResponse({ items: [alert('b1', { stream_name: 'B1-MARK' })], total: 1, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  // Start triage from card (no drawer)
  const firstCard = document.querySelector('.alert-card')
  click(byText('button', '真警', firstCard))
  await act(async () => {
    await flush(2)
  })
  // Change status filter -> new generation, new list items
  setSelect(document.querySelector('select[aria-label="按处置状态筛选"]'), 'pending')
  await act(async () => {
    await flush(6)
  })
  assert.equal(document.querySelectorAll('.alert-card').length, 1)
  assert.match(text(document.querySelector('.alert-card')), /B1-MARK/)

  await act(async () => {
    triage.resolve(jsonResponse(alert('a1', { status: 'confirmed' })))
    await flush(6)
  })
  // New generation list remains untouched
  assert.equal(document.querySelectorAll('.alert-card').length, 1)
  assert.match(text(document.querySelector('.alert-card')), /B1-MARK/)
})

test('deep-link lookup: stale response after drawer opened manually is ignored (fb96771)', async () => {
  const lookup = deferred()
  window.location.hash = '#alerts/target-x'
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.includes('q=target-x')) return lookup.promise
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items: [alert('a1'), alert('a2')], total: 2, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  // List loaded (doesn't contain target-x) -> deep-link lookup dispatched
  assert.equal(document.querySelectorAll('.alert-card').length, 2)

  // User opens a different alert manually while lookup is pending
  click(byText('button', '核查', document.querySelector('.alert-card')))
  let drawer = document.querySelector('.drawer-panel')
  assert.match(text(drawer), /告警 ID：a1/)

  // Lookup resolves late with target-x -> must NOT replace the drawer
  await act(async () => {
    lookup.resolve(
      jsonResponse({ items: [alert('target-x')], total: 1, page: 1, page_size: 20 }),
    )
    await flush(6)
  })
  drawer = document.querySelector('.drawer-panel')
  assert.match(text(drawer), /告警 ID：a1/, 'manual drawer target must be preserved')
})

test('deep-link lookup: opens drawer when response arrives with same drawer session', async () => {
  const lookup = deferred()
  window.location.hash = '#alerts/target-x'
  setFetch(async (url) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.includes('q=target-x')) return lookup.promise
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items: [alert('a1')], total: 1, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  await act(async () => {
    lookup.resolve(
      jsonResponse({ items: [alert('target-x')], total: 1, page: 1, page_size: 20 }),
    )
    await flush(6)
  })
  const drawer = document.querySelector('.drawer-panel')
  assert.ok(drawer, 'deep link should open drawer')
  assert.match(text(drawer), /告警 ID：target-x/)
})

test('batch confirm: generation change while confirm dialog open cancels dispatch', async () => {
  let batchCalls = 0
  let listCalls = 0
  let confirmDeferred
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.includes('/batch-triage')) {
      batchCalls += 1
      return jsonResponse({ ok: true, updated: 3 })
    }
    if (url.startsWith('/api/v1/alerts')) {
      listCalls += 1
      return jsonResponse({
        items: [alert('a1'), alert('a2'), alert('a3'), alert('a4')],
        total: 4,
        page: 1,
        page_size: 12,
      })
    }
    return jsonResponse({})
  })

  const ctxConfirm = async () => {
    confirmDeferred = deferred()
    return confirmDeferred.promise
  }
  const ctx = {
    data: { streams: [] },
    refresh: () => {},
    notice: (message, tone) => notices.push({ message, tone }),
    live: 'connected',
    navigate: () => {},
    theme: 'light',
    setTheme: () => {},
    openSpotlight: () => {},
    confirm: ctxConfirm,
    registerUnsavedGuard: () => () => {},
  }
  await act(async () => {
    root.render(h(Console.Provider, { value: ctx }, h(AlertsPanel)))
  })
  await act(async () => {
    await flush(6)
  })

  // Select 3 via checkboxes
  const boxes = Array.from(document.querySelectorAll('.alert-card input[type="checkbox"]'))
  assert.equal(boxes.length, 4)
  for (const box of boxes.slice(0, 3)) click(box)
  assert.match(text(document.body), /已勾选\s*3\s*条告警/)

  click(byText('button', '批量忽略'))
  await act(async () => {
    await flush(2)
  })
  assert.ok(confirmDeferred, 'confirm dialog should be shown for >=3 items')

  // While confirm is pending, change filter -> new list generation
  setSelect(document.querySelector('select[aria-label="按处置状态筛选"]'), 'pending')
  await act(async () => {
    await flush(4)
  })
  const callsBeforeConfirm = listCalls

  await act(async () => {
    confirmDeferred.resolve(true)
    await flush(6)
  })
  assert.equal(batchCalls, 0, 'batch mutation must be cancelled after generation change')
  assert.equal(listCalls, callsBeforeConfirm, 'no extra list reload after cancellation')
  assert.ok(
    notices.some((n) => n.message.includes('列表条件已变更，已取消本次批量提交')),
    'cancellation notice should be shown',
  )
})

test('batch submit: post-await stale generation does not trigger extra list reload', async () => {
  const batch = deferred()
  let batchCalls = 0
  let listCalls = 0
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.includes('/batch-triage')) {
      batchCalls += 1
      return batch.promise
    }
    if (url.startsWith('/api/v1/alerts')) {
      listCalls += 1
      return jsonResponse({
        items: [alert('a1'), alert('a2')],
        total: 2,
        page: 1,
        page_size: 12,
      })
    }
    return jsonResponse({})
  })

  await renderPanel()
  const boxes = Array.from(document.querySelectorAll('.alert-card input[type="checkbox"]'))
  for (const box of boxes) click(box)
  click(byText('button', '批量忽略'))
  await act(async () => {
    await flush(4)
  })
  assert.equal(batchCalls, 1, '2 items submit without confirm dialog')

  // Change filter while batch request in flight -> new list generation
  setSelect(document.querySelector('select[aria-label="按处置状态筛选"]'), 'pending')
  await act(async () => {
    await flush(4)
  })
  const listCallsAfterFilter = listCalls

  await act(async () => {
    batch.resolve(jsonResponse({ ok: true, updated: 2 }))
    await flush(6)
  })
  assert.equal(listCalls, listCallsAfterFilter, 'stale batch must not trigger another list reload')
})

function setInput(el, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set
  act(() => {
    setter.call(el, value)
    el.dispatchEvent(new Event('input', { bubbles: true }))
    el.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

test('semantic search renders visual_hybrid mode, latency, gradient scores, search_reason, and top 3 visual tags', async () => {
  const searchPayloads = []
  setFetch(async (url, method, init) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.startsWith('/api/v1/alerts/search') && method === 'POST') {
      searchPayloads.push(JSON.parse(init.body || '{}'))
      return jsonResponse({
        query: '白色衣服 手机',
        search_mode: 'visual_hybrid',
        latency_ms: 12.4,
        visual_indexed: 18,
        total: 2,
        items: [
          alert('v1', {
            search_score: 0.94,
            search_reason: '命中视觉特征：白色上衣、手机',
            visual_index: {
              objects: ['person', 'cell phone'],
              object_zh: ['人', '手机'],
              colors: ['白色', '黑色'],
              person_attributes: [
                { upper_color: '白色', lower_color: '黑色', has_phone: true, has_bag: false },
              ],
              tags: ['白色上衣', '手持手机', '人', '白色衣服', '白色上衣'],
              caption: '画面中可见1人（穿白色上衣、黑色下装，疑似手持手机）',
              vlm_caption: '一名穿白色上衣的人员站在红色凳子旁手持手机',
              vlm_indexed: true,
            },
            vlm_review: {
              model: 'qwen3-vl:2b',
              confirmed: true,
              description: '人员穿白色上衣并持手机',
              reason: '画面清晰可见',
              scene_tags: ['白色上衣', '手持手机', '办公区'],
              latency_ms: 350,
              input_tokens: 120,
              output_tokens: 45,
            },
          }),
          alert('v2', {
            search_score: 0.68,
            search_reason: '命中检测目标：人员入侵',
            visual_index: {
              tags: ['人'],
            },
          }),
        ],
      })
    }
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items: [alert('a1')], total: 1, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  const input = document.querySelector('input[placeholder*="以文搜图"]')
  assert.ok(input, 'search input should advertise 以文搜图')
  setInput(input, '白色衣服 手机')
  click(byText('button', '语义搜索'))
  await act(async () => {
    await flush(6)
  })

  assert.equal(searchPayloads.length, 1)
  assert.equal(searchPayloads[0].query, '白色衣服 手机')

  const banner = document.querySelector('.feed-buffer-bar')
  assert.ok(banner, 'semantic hit banner should be rendered')
  const bannerText = text(banner)
  assert.match(bannerText, /命中\s*2\s*条/)
  assert.match(bannerText, /12\.4 ms/)
  assert.match(bannerText, /视觉特征混合检索/)
  assert.match(bannerText, /视觉索引\s*18\s*条/)

  const cards = Array.from(document.querySelectorAll('.alert-card'))
  assert.equal(cards.length, 2)
  assert.match(text(cards[0]), /匹配\s*94%/)
  assert.match(text(cards[0]), /命中视觉特征：白色上衣、手机/)
  const firstCardTags = Array.from(cards[0].querySelectorAll('.alert-visual-tag')).map((el) =>
    text(el),
  )
  assert.deepEqual(firstCardTags, ['白色上衣', '手持手机', '人'])
  assert.match(text(cards[1]), /匹配\s*68%/)
  assert.match(text(cards[1]), /命中检测目标：人员入侵/)

  // Open detail drawer and verify 视觉检索特征 + VLM scene_tags
  click(byText('button', '核查', cards[0]))
  const drawer = document.querySelector('.drawer-panel')
  assert.ok(drawer)
  const visualSection = drawer.querySelector('[aria-label="视觉检索特征"]')
  assert.ok(visualSection, 'drawer should render 视觉检索特征 section')
  const vsText = text(visualSection)
  assert.match(vsText, /一名穿白色上衣的人员站在红色凳子旁手持手机/)
  assert.ok(
    vsText.indexOf('一名穿白色上衣的人员站在红色凳子旁手持手机') <
      vsText.indexOf('画面中可见1人（穿白色上衣、黑色下装，疑似手持手机）'),
    'vlm_caption should be shown before caption',
  )
  assert.match(vsText, /人员 #1：白色上衣 · 黑色下装 · 手持手机/)
  assert.match(vsText, /白色衣服/)
  assert.match(text(drawer), /办公区/)
})

test('semantic search mode badges map llm_rerank and lexical_hybrid', async () => {
  let mode = 'llm_rerank'
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.startsWith('/api/v1/alerts/search') && method === 'POST') {
      return jsonResponse({
        query: '测试',
        search_mode: mode,
        latency_ms: 8,
        total: 1,
        items: [alert('m1', { search_score: 0.82 })],
      })
    }
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items: [], total: 0, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  const input = document.querySelector('input[placeholder*="以文搜图"]')
  setInput(input, '测试')
  click(byText('button', '语义搜索'))
  await act(async () => {
    await flush(6)
  })
  assert.match(text(document.querySelector('.feed-buffer-bar')), /语义重排/)
  assert.match(text(document.querySelector('.feed-buffer-bar')), /8 ms/)

  mode = 'lexical_hybrid'
  click(byText('button', '语义搜索'))
  await act(async () => {
    await flush(6)
  })
  assert.match(text(document.querySelector('.feed-buffer-bar')), /词法混合/)
})

test('card visual tags denoise generic person duplicates and prioritize color, gender, action, and object tags', async () => {
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.startsWith('/api/v1/alerts/search') && method === 'POST') {
      return jsonResponse({
        query: '白衣女孩 手机',
        search_mode: 'visual_hybrid',
        latency_ms: 7.2,
        visual_indexed: 12,
        total: 3,
        items: [
          alert('t1', {
            search_score: 0.95,
            visual_index: {
              tags: ['人', '人员', '冰箱', '红色椅子', '女孩', '白色衣服', '白色上衣', '手持手机'],
            },
          }),
          alert('t2', {
            search_score: 0.72,
            visual_index: {
              tags: ['人', '人员', '手机'],
            },
          }),
          alert('t3', {
            search_score: 0.55,
            visual_index: {
              tags: ['人', '人员'],
            },
          }),
        ],
      })
    }
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items: [], total: 0, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  const input = document.querySelector('input[placeholder*="以文搜图"]')
  setInput(input, '白衣女孩 手机')
  click(byText('button', '语义搜索'))
  await act(async () => {
    await flush(6)
  })

  const cards = Array.from(document.querySelectorAll('.alert-card'))
  assert.equal(cards.length, 3)
  assert.deepEqual(
    Array.from(cards[0].querySelectorAll('.alert-visual-tag')).map((el) => text(el)),
    ['女孩', '白色衣服', '手持手机'],
  )
  assert.deepEqual(
    Array.from(cards[1].querySelectorAll('.alert-visual-tag')).map((el) => text(el)),
    ['手机', '人'],
  )
  assert.deepEqual(
    Array.from(cards[2].querySelectorAll('.alert-visual-tag')).map((el) => text(el)),
    ['人'],
  )
})

test('reindex button calls POST /api/v1/alerts/reindex with force and limit, notifies updated count, and reruns active search', async () => {
  let searchCalls = 0
  let reindexCalls = 0
  let reindexMethod = ''
  let reindexBody = null
  setFetch(async (url, method, init) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.startsWith('/api/v1/alerts/reindex')) {
      reindexCalls += 1
      reindexMethod = method
      reindexBody = JSON.parse(init.body || '{}')
      return jsonResponse({
        ok: true,
        processed: 5,
        updated: 4,
        skipped: 1,
        failed: 0,
        latency_ms: 95,
        vlm_queued: 3,
      })
    }
    if (url.startsWith('/api/v1/alerts/search') && method === 'POST') {
      searchCalls += 1
      return jsonResponse({
        query: '白衣',
        search_mode: 'visual_hybrid',
        latency_ms: 10,
        visual_indexed: searchCalls === 1 ? 0 : 4,
        total: searchCalls === 1 ? 0 : 1,
        items:
          searchCalls === 1
            ? []
            : [alert('r1', { search_score: 0.91, search_reason: '命中视觉特征：白衣' })],
      })
    }
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items: [], total: 0, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  const input = document.querySelector('input[placeholder*="以文搜图"]')
  setInput(input, '白衣')
  click(byText('button', '语义搜索'))
  await act(async () => {
    await flush(6)
  })
  assert.equal(searchCalls, 1)
  assert.equal(document.querySelectorAll('.alert-card').length, 0)

  click(byText('button', '补建视觉索引'))
  await act(async () => {
    await flush(6)
  })
  assert.equal(reindexCalls, 1)
  assert.equal(reindexMethod, 'POST')
  assert.deepEqual(reindexBody, { force: true, limit: 500 })
  assert.equal(searchCalls, 2, 'active semantic search should rerun after reindex')
  assert.equal(document.querySelectorAll('.alert-card').length, 1)
  assert.match(text(document.querySelector('.alert-card')), /命中视觉特征：白衣/)
  assert.ok(
    notices.some(
      (n) =>
        n.tone === 'success' &&
        n.message.includes('更新 4 条') &&
        n.message.includes('，后台 VLM 语义标注已入队 3 条'),
    ),
    'notice should report updated count and vlm_queued count',
  )
})

test('triage in semantic search mode preserves search_score, search_reason, and visual_index', async () => {
  setFetch(async (url, method) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.startsWith('/api/v1/alerts/search') && method === 'POST') {
      return jsonResponse({
        query: '手机',
        search_mode: 'visual_hybrid',
        latency_ms: 9,
        total: 1,
        items: [
          alert('s1', {
            search_score: 0.87,
            search_reason: '命中视觉特征：手机',
            visual_index: { tags: ['手持手机'] },
          }),
        ],
      })
    }
    if (url.includes('/triage') && method === 'POST') {
      // Simulate backend returning updated record without search fields or visual_index
      return jsonResponse(alert('s1', { status: 'confirmed' }))
    }
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({ items: [], total: 0, page: 1, page_size: 12 })
    }
    return jsonResponse({})
  })

  await renderPanel()
  const input = document.querySelector('input[placeholder*="以文搜图"]')
  setInput(input, '手机')
  click(byText('button', '语义搜索'))
  await act(async () => {
    await flush(6)
  })

  const card = document.querySelector('.alert-card')
  click(byText('button', '真警', card))
  await act(async () => {
    await flush(6)
  })

  const updatedCard = document.querySelector('.alert-card')
  assert.match(text(updatedCard), /匹配\s*87%/)
  assert.match(text(updatedCard), /命中视觉特征：手机/)
  assert.match(text(updatedCard), /手持手机/)
})

test('image search supports find-similar button with filters and image banner', async () => {
  const searchPayloads = []
  setFetch(async (url, method, init) => {
    if (url.startsWith('/api/v1/alerts/stats')) return jsonResponse(STATS)
    if (url.startsWith('/api/v1/alerts/search') && method === 'POST') {
      const body = JSON.parse(init.body || '{}')
      searchPayloads.push(body)
      return jsonResponse({
        query: '',
        source_alert_id: body.source_alert_id ?? null,
        search_mode: 'image_similarity',
        latency_ms: 11,
        visual_indexed: 5,
        image_indexed: 4,
        total: 1,
        items: [
          alert('sim-2', {
            search_score: 0.91,
            search_reason: '视觉特征相似：结构 92% · 色彩布局 90%',
          }),
        ],
      })
    }
    if (url.startsWith('/api/v1/alerts')) {
      return jsonResponse({
        items: [alert('sim-1', { stream_id: 'cam_a', stream_name: '通道A' })],
        total: 1,
        page: 1,
        page_size: 12,
      })
    }
    return jsonResponse({})
  })

  await renderPanel()
  const card = document.querySelector('.alert-card')
  click(byText('button', '找相似', card))
  await act(async () => {
    await flush(6)
  })

  assert.equal(searchPayloads.length, 1)
  assert.equal(searchPayloads[0].source_alert_id, 'sim-1')
  assert.match(text(document.body), /已排除自身/)
  assert.match(text(document.body), /以图搜图/)
  assert.match(text(document.body), /图像特征\s*4\s*条/)

  const fileInput = document.querySelector('input[type="file"][aria-label*="以图搜图"]')
  assert.ok(fileInput)
  assert.equal(fileInput.getAttribute('accept'), 'image/jpeg,image/png,image/webp,image/bmp')
  const gifFile = new window.File(['GIF89a'], 'anim.gif', { type: 'image/gif' })
  Object.defineProperty(fileInput, 'files', { value: [gifFile], configurable: true })
  act(() => {
    fileInput.dispatchEvent(new window.Event('change', { bubbles: true }))
  })
  await act(async () => {
    await flush(3)
  })
  assert.equal(searchPayloads.length, 1, 'GIF upload must be rejected on client before request')
  assert.ok(
    notices.some((n) => n.tone === 'error' && /JPEG、PNG、WebP 或 BMP/.test(n.message)),
    'notice should explain supported image formats',
  )
})
