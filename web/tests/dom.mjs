// Shared jsdom harness for lightweight component regression tests (no vitest/jest dependency).
import { JSDOM } from 'jsdom'

export function setupDom(hash = '') {
  const dom = new JSDOM('<!doctype html><html><body><div id="root"></div></body></html>', {
    url: `http://localhost/${hash}`,
    pretendToBeVisual: true,
  })
  const { window } = dom

  const define = (key, value) =>
    Object.defineProperty(globalThis, key, { value, configurable: true, writable: true })
  define('window', window)
  define('document', window.document)
  define('location', window.location)
  define('navigator', window.navigator)
  define('history', window.history)
  define('localStorage', window.localStorage)
  define('HTMLElement', window.HTMLElement)
  define('HTMLInputElement', window.HTMLInputElement)
  define('HTMLSelectElement', window.HTMLSelectElement)
  define('Element', window.Element)
  define('Node', window.Node)
  define('Event', window.Event)
  define('MouseEvent', window.MouseEvent)
  define('KeyboardEvent', window.KeyboardEvent)
  define('FormData', window.FormData)
  define('getComputedStyle', window.getComputedStyle.bind(window))
  define(
    'requestAnimationFrame',
    window.requestAnimationFrame?.bind(window) ?? ((cb) => setTimeout(cb, 0)),
  )
  define('cancelAnimationFrame', window.cancelAnimationFrame?.bind(window) ?? clearTimeout)
  define('IS_REACT_ACT_ENVIRONMENT', true)

  class ResizeObserverStub {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  globalThis.ResizeObserver = window.ResizeObserver = ResizeObserverStub
  if (!window.matchMedia) {
    window.matchMedia = () => ({
      matches: false,
      media: '',
      addEventListener() {},
      removeEventListener() {},
      addListener() {},
      removeListener() {},
      dispatchEvent() {
        return false
      },
    })
  }
  globalThis.matchMedia = window.matchMedia
  window.HTMLElement.prototype.scrollIntoView = function scrollIntoView() {}
  window.Element.prototype.scrollIntoView = window.HTMLElement.prototype.scrollIntoView

  return dom
}

export function jsonResponse(data, status = 200) {
  const text = JSON.stringify(data)
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Error',
    headers: { get: () => null },
    text: async () => text,
    json: async () => data,
    blob: async () => new Blob([text]),
  }
}

export function errorResponse(status, message) {
  return jsonResponse({ error: { message } }, status)
}

export function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

export async function flush(times = 3) {
  for (let i = 0; i < times; i++) {
    await new Promise((r) => setTimeout(r, 0))
  }
}
