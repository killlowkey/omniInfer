export type Entity = { id: string; name: string }
type Weights = { path?: string; labels?: string[]; device?: 'cpu' | 'cuda' }

export type Algorithm = Entity &
  Weights & {
    engine: 'plugin' | 'http' | 'mock' | 'onnx' | 'ultralytics'
    url?: string
    plugin?: string
    threshold?: number
    created?: number
  }

export type Model = Entity &
  Weights & {
    type?: 'llm' | 'vlm' | 'cv' | 'embedding'
    engine: 'mock' | 'openai' | 'anthropic' | 'vllm' | 'onnx' | 'ultralytics'
    model?: string
    base_url?: string
    key_env?: string
    fallback_id?: string
    deployed_on?: string
    created?: number
  }

export type Base = Entity & { embedding_model?: string; created?: number }

export type KbDocument = {
  id: string
  title: string
  chunks: number
  chars: number
  preview: string
}

export type Chunk = {
  id: number
  title: string
  index: number
  content: string
  document: string
  score?: number
}

export type StepType =
  | 'input'
  | 'algorithm'
  | 'condition'
  | 'roi_crop'
  | 'kb_retrieve'
  | 'vlm_analyze'
  | 'llm_reason'
  | 'webhook_push'

export type Step = {
  id: string
  type: StepType
  x?: number
  y?: number
  algorithm_id?: string
  model?: string
  kb_id?: string
  webhook_id?: string
  prompt?: string
  top_k?: number
  field?: string
  op?: string
  value?: boolean | number
  event?: string
}

export type PipelineEdge = { source: string; target: string; when?: boolean }

export type Pipeline = Entity & {
  nodes: Step[]
  edges: PipelineEdge[]
  created?: number
}

export type Stream = Entity & {
  url: string
  fps: number
  threshold: number
  cooldown: number
  diff?: number
  algorithm_id: string
  pipeline_id: string
  running?: boolean
  node_id?: string
  created?: number
}

export type StreamSnapshot = {
  id: string
  running: boolean
  image?: string | null
  detections?: Detection[]
  score?: number
  frames_sampled?: number
  triggers?: number
  updated_at?: number
  error?: string | null
}

export type Log = {
  id: string
  event: string
  created: number
  data: Record<string, unknown>
}

export type TraceEntry = {
  id: string
  type: StepType | string
  condition?: boolean | null
  duration_ms?: number
  output?: Record<string, unknown> | null
}

export type Detection = {
  label?: string
  score?: number
  box?: number[]
}

export type PipelineRunResult = {
  run_id?: string
  pipeline_id?: string
  query?: string
  score?: number
  detections?: Detection[]
  confirmed?: boolean
  description?: string
  citations?: Chunk[]
  answer?: string
  filtered?: boolean
  trace?: TraceEntry[]
  [key: string]: unknown
}

export type RunRecord = {
  id: string
  created: number
  pipeline_id?: string
  error?: string
  result?: PipelineRunResult
}

export type JobRecord = {
  id: string
  owner: string
  status: 'pending' | 'completed' | 'failed'
  created: number
  pipeline_id: string
  result?: PipelineRunResult
  error?: string
}

export type Worker = {
  id: string
  url: string
  devices: { kind: string; name: string; free_mb: number }[]
  load: number
  plugins: string[]
  seen: number
  disabled_until?: number
}

export type WeightFile = {
  name: string
  path: string
  size: number
  format: string
  modified?: number
  labels?: string[]
  input_shape?: number[]
}

export type Hook = Entity & {
  url: string
  format: 'json' | 'dingtalk' | 'feishu' | 'wecom'
  events: string[]
  secret?: string
  created?: number
}

export type AppKey = Entity & {
  qps: number
  scopes: string[]
  callback_id?: string
  key?: string
  created?: number
  rotated_at?: number
}

export type Delivery = {
  id: string
  webhook_id: string
  event: string
  status: 'pending' | 'delivered' | 'failed'
  attempts: number
  created: number
  error?: string
}

export type Metrics = Partial<
  Record<'algorithm' | 'chat' | 'embedding' | 'delivered' | 'failed' | 'alerts', number>
>

export type Resources = {
  models: Model
  algorithms: Algorithm
  'knowledge-bases': Base
  pipelines: Pipeline
  streams: Stream
  apps: AppKey
  webhooks: Hook
}

export type Data = { [K in keyof Resources]: Resources[K][] } & {
  nodes: Worker[]
  events: Log[]
  deliveries: Delivery[]
  runs: RunRecord[]
  jobs: JobRecord[]
  metrics: Metrics
}

export const isLocalHost = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)
export let token = sessionStorage.getItem('omni-key') ?? (isLocalHost ? 'local-admin' : '')

export function setToken(key: string) {
  if (key) sessionStorage.setItem('omni-key', key)
  else sessionStorage.removeItem('omni-key')
  token = key
}

export async function request<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  method = body === undefined ? 'GET' : 'POST',
): Promise<T> {
  const response = await fetch(path.startsWith('/') ? path : '/api/v1/' + path, {
    signal,
    method,
    body: body === undefined ? undefined : JSON.stringify(body),
    headers: {
      Authorization: 'Bearer ' + token,
      'Content-Type': 'application/json',
    },
  })
  const text = await response.text()
  if (!response.ok) {
    let error: string | undefined
    try {
      error = JSON.parse(text).error?.message
    } catch {
      error = text.slice(0, 240)
    }
    throw Error(response.status === 401 ? '认证失败，请检查管理密钥' : error || response.statusText)
  }
  return JSON.parse(text)
}

export function save<K extends keyof Resources>(
  kind: K,
  data: Omit<Resources[K], 'id'> & { id?: string },
) {
  return request<Resources[K]>(kind, data)
}

export function remove(kind: keyof Resources, id: string) {
  return request(kind + '/' + id, undefined, undefined, 'DELETE')
}

export function getStreamSnapshot(id: string, signal?: AbortSignal) {
  return request<StreamSnapshot>(`streams/${id}/snapshot`, undefined, signal)
}

export function listKbDocuments(kbId: string, signal?: AbortSignal) {
  return request<KbDocument[]>(`knowledge-bases/${kbId}/documents`, undefined, signal)
}

export function deleteKbDocument(kbId: string, docId: string) {
  return request<{ ok: boolean; removed_chunks: number }>(
    `knowledge-bases/${kbId}/documents/${docId}`,
    undefined,
    undefined,
    'DELETE',
  )
}

export function rotateAppKey(id: string) {
  return request<AppKey>(`apps/${id}/rotate`, {})
}

export function pingNode(id: string) {
  return request<{ ok: boolean; node_id: string; latency_ms: number }>(`nodes/${id}/ping`, {})
}

export async function listWeights(signal?: AbortSignal): Promise<WeightFile[]> {
  const res = await request<{ weights: WeightFile[] }>('weights', undefined, signal)
  return res.weights ?? []
}

export async function uploadWeight(file: File): Promise<WeightFile> {
  const res = await fetch('/api/v1/weights?name=' + encodeURIComponent(file.name), {
    method: 'POST',
    headers: {
      Authorization: 'Bearer ' + token,
      'Content-Type': 'application/octet-stream',
    },
    body: file,
  })
  const text = await res.text()
  if (!res.ok) {
    let error: string | undefined
    try {
      error = JSON.parse(text).error?.message
    } catch {
      error = text.slice(0, 240)
    }
    throw Error(res.status === 401 ? '认证失败，请检查管理密钥' : error || res.statusText)
  }
  return JSON.parse(text) as WeightFile
}

export function deleteWeight(name: string) {
  return request<{ ok: boolean; name: string }>(
    'weights/' + encodeURIComponent(name),
    undefined,
    undefined,
    'DELETE',
  )
}

export function submitJob(pipeline_id: string, input: Record<string, unknown>) {
  return request<JobRecord>('/open/v1/jobs', { pipeline_id, input })
}

export type ChatTurn = {
  role: 'system' | 'user' | 'assistant'
  content:
    | string
    | (
        | { type: 'text'; text: string }
        | { type: 'image_url'; image_url: { url: string } }
      )[]
}

export async function streamChat({
  protocol,
  model,
  messages,
  temperature,
  maxTokens,
  signal,
  onDelta,
}: {
  protocol: 'openai' | 'anthropic'
  model: string
  messages: ChatTurn[]
  temperature: number
  maxTokens: number
  signal: AbortSignal
  onDelta: (chunk: string) => void
}) {
  const path = protocol === 'anthropic' ? '/v1/messages' : '/v1/chat/completions'
  const res = await fetch(path, {
    method: 'POST',
    signal,
    headers: {
      Authorization: 'Bearer ' + token,
      'Content-Type': 'application/json',
      ...(protocol === 'anthropic' ? { 'anthropic-version': '2023-06-01' } : {}),
    },
    body: JSON.stringify({
      model,
      messages,
      temperature,
      max_tokens: maxTokens,
      stream: true,
    }),
  })
  if (!res.ok || !res.body) {
    const text = await res.text()
    let message = res.statusText
    try {
      message = JSON.parse(text).error?.message ?? message
    } catch {
      if (text) message = text.slice(0, 200)
    }
    throw Error(message)
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buf = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    const lines = (buf + value).split('\n')
    buf = lines.pop() ?? ''
    for (const raw of lines) {
      const line = raw.trim()
      if (!line.startsWith('data:')) continue
      const payload = line.slice(5).trim()
      if (!payload || payload === '[DONE]') continue
      try {
        const parsed = JSON.parse(payload)
        if (parsed.type === 'error' || parsed.error) {
          throw Error(parsed.error?.message ?? '推理流中断')
        }
        if (protocol === 'anthropic') {
          if (parsed.type === 'content_block_delta' && typeof parsed.delta?.text === 'string') {
            onDelta(parsed.delta.text)
          }
        } else {
          const delta = parsed.choices?.[0]?.delta?.content
          if (typeof delta === 'string' && delta) onDelta(delta)
        }
      } catch (err) {
        if (err instanceof Error && err.message !== 'Unexpected end of JSON input') {
          if (payload.includes('"error"')) throw err
        }
      }
    }
  }
}

export async function load(signal: AbortSignal): Promise<Data> {
  const keys = [
    'models',
    'algorithms',
    'knowledge-bases',
    'pipelines',
    'streams',
    'apps',
    'webhooks',
    'nodes',
    'events',
    'deliveries',
    'runs',
    'jobs',
    'metrics',
  ] as const
  const pairs = await Promise.all(
    keys.map(async (k) => [k, await request<Data[typeof k]>(k, undefined, signal)]),
  )
  return Object.fromEntries(pairs) as Data
}

export async function eventStream(
  signal: AbortSignal,
  receive: (log: Log) => void,
  opened: () => void,
) {
  const res = await fetch('/api/v1/events/stream', {
    headers: { Authorization: 'Bearer ' + token },
    signal,
  })
  if (!res.ok || !res.body) throw Error(res.statusText)
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  opened()
  let buf = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) return
    const lines = (buf + value).split('\n')
    buf = lines.pop()!
    for (const line of lines) {
      if (line.startsWith('data:')) {
        try {
          receive(JSON.parse(line.slice(5)))
        } catch {
          // ignore malformed SSE chunk
        }
      }
    }
  }
}
