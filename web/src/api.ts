export type Entity = { id: string; name: string }
type Weights = { path?: string; labels?: string[]; device?: string }

export type Algorithm = Entity &
  Weights & {
    engine: string
    url?: string
    plugin?: string
    threshold?: number
    iou_threshold?: number
    classes?: string[]
    precision?: string
    annotate?: boolean
    max_det?: number
    batch_size?: number
    tracker?: string
    roi?: number[][]
    params?: Record<string, unknown>
    created?: number
  }

export type Model = Entity &
  Weights & {
    type?: 'llm' | 'vlm' | 'cv' | 'embedding'
    engine: string
    model?: string
    base_url?: string
    key_env?: string
    fallback_id?: string
    deployed_on?: string
    disabled?: boolean
    supports_vision?: boolean
    capabilities?: string[]
    created?: number
  }

const VISION_CAP_KEYS = new Set(['vision', 'image', 'images', 'multimodal', 'vlm'])
const VISION_TOKEN_SET = new Set([
  'vl',
  'vlm',
  'vision',
  'llava',
  'qvq',
  'internvl',
  'pixtral',
  'moondream',
  'glm4v',
  'omnivl',
])
const VISION_SUBSTR_LIST = [
  'minicpm-v',
  'gpt-4o',
  'gpt-4.1',
  'gemini',
  'claude-3',
  'claude-4',
  'glm-4v',
  'qwen-vl',
  'qwen2-vl',
  'qwen2.5-vl',
  'qwen3-vl',
  'qwen-omni',
]
const TEXT_ONLY_SUBSTR_LIST = [
  'qwen2.5',
  'qwen2',
  'deepseek-chat',
  'deepseek-r1',
  'deepseek-v3',
  'deepseek-coder',
  'codellama',
  'llama',
  'mistral',
  'starcoder',
  'bge-',
  'text-embedding',
]

function hintLooksVision(m: Model): boolean {
  const raw = `${m.id} ${m.model ?? ''}`.toLowerCase()
  const tokens = raw.split(/[-_/:.\s]+/).filter(Boolean)
  if (tokens.some((t) => VISION_TOKEN_SET.has(t))) return true
  return VISION_SUBSTR_LIST.some((kw) => raw.includes(kw))
}

function hintLooksTextOnly(m: Model): boolean {
  const raw = `${m.id} ${m.model ?? ''}`.toLowerCase()
  return TEXT_ONLY_SUBSTR_LIST.some((kw) => raw.includes(kw))
}

export function isExplicitVisionModel(m: Model | undefined | null): boolean {
  if (!m) return false
  if (typeof m.supports_vision === 'boolean') return m.supports_vision
  if (Array.isArray(m.capabilities) && m.capabilities.length > 0) {
    return m.capabilities.some(
      (c) => typeof c === 'string' && VISION_CAP_KEYS.has(c.trim().toLowerCase()),
    )
  }
  if (m.engine === 'local_vision') return true
  if (m.type === 'vlm') return true
  if (m.type) return false
  return hintLooksVision(m)
}

export function modelSupportsVision(m: Model | undefined | null): boolean {
  if (!m) return false
  if (typeof m.supports_vision === 'boolean') return m.supports_vision
  if (Array.isArray(m.capabilities) && m.capabilities.length > 0) {
    return m.capabilities.some(
      (c) => typeof c === 'string' && VISION_CAP_KEYS.has(c.trim().toLowerCase()),
    )
  }
  if (m.engine === 'mock' || m.engine === 'local_vision') return true
  if (m.type === 'vlm') return true
  if (m.type === 'llm' || m.type === 'cv' || m.type === 'embedding') return false
  if (m.type) return false
  return hintLooksVision(m) ? true : !hintLooksTextOnly(m)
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
  value?: boolean | number | string | number[]
  event?: string
  max_crops?: number
  pad_ratio?: number
  keep_full_image?: boolean
}

export type PipelineEdge = { source: string; target: string; when?: boolean }

export type Pipeline = Entity & {
  nodes: Step[]
  edges: PipelineEdge[]
  created?: number
}

export type StreamScheduleWindow = {
  days: number[]
  start: string
  end: string
}

export type StreamTripwire = {
  points: number[][]
  direction?: 'both' | 'a_to_b' | 'b_to_a'
}

export type AnalysisMode = 'small_only' | 'hybrid' | 'large_only'

export type EngineConfig = {
  engine: string
  weight?: string
  path?: string
  device?: string
  precision?: string
  url?: string
  threshold?: number
}

export type StreamPluginMount = {
  plugin: string
  enabled: boolean
  classes?: string[]
  threshold?: number
  params?: Record<string, unknown>
}

export type VlmReviewConfig = {
  model?: string
  prompt?: string
  trigger_strategy?: 'always' | 'gray_zone' | 'by_label'
  low_threshold?: number
  high_threshold?: number
  trigger_labels?: string[]
  evidence_mode?: 'full' | 'full_and_crops' | 'full_and_temporal' | 'all'
  max_crops?: number
  pad_ratio?: number
  decision_mode?: 'vlm_veto' | 'vlm_enhance' | 'consensus'
  vlm_weight?: number
  consensus_threshold?: number
}

export type Stream = Entity & {
  url: string
  fps: number
  threshold: number
  cooldown: number
  diff?: number
  algorithm_id?: string
  pipeline_id?: string
  analysis_mode?: AnalysisMode
  engine_config?: EngineConfig
  plugins?: StreamPluginMount[]
  vlm_review?: VlmReviewConfig
  detect_mode?: 'small_model' | 'zero_shot'
  zero_shot_prompt?: string
  min_dwell_sec?: number
  engine?: string
  region?: string
  mode?: string
  protocol?: string
  device_id?: string
  channel_id?: string
  transport?: string
  annotate?: boolean
  roi?: number[][]
  exclude_rois?: number[][][]
  tripwire?: StreamTripwire | null
  schedule?: StreamScheduleWindow[]
  classes?: string[]
  tenant?: string
  running?: boolean
  node_id?: string
  created?: number
  persisted?: boolean
}

export type AlertEvidence = {
  full?: string
  annotated?: string
  strip?: string
  crops?: string[]
}

export type AlertPersonAttribute = {
  upper_color?: string
  lower_color?: string
  has_phone?: boolean
  has_bag?: boolean
  box?: number[]
}

export type AlertVisualIndex = {
  objects?: string[]
  object_zh?: string[]
  colors?: string[]
  person_attributes?: AlertPersonAttribute[]
  tags?: string[]
  caption?: string
  vlm_caption?: string
  vlm_indexed?: boolean
  image_feature_version?: number
  dhash?: string
  color_hist?: number[]
}

export type AlertSearchMode =
  | 'visual_hybrid'
  | 'lexical_hybrid'
  | 'llm_rerank'
  | 'image_similarity'
  | string

export type AlertRecord = {
  id: string
  run_id: string
  pipeline_id: string
  stream_id?: string | null
  stream_name?: string | null
  analysis_mode?: AnalysisMode | null
  engine?: string | null
  active_plugins?: string[]
  trigger_route?: string | null
  evidence_mode?: string | null
  decision_mode?: string | null
  fused_score?: number | null
  created: number
  triage_result: 'confirmed' | 'filtered' | 'direct_confirmed' | 'rule_filtered' | 'screened'
  status: 'pending' | 'confirmed' | 'false_positive' | 'ignored' | 'auto_filtered'
  risk_level: 'low' | 'medium' | 'high'
  small_model: {
    algorithm_id?: string
    engine?: string | null
    plugins?: string[]
    score: number
    detections: Detection[]
    detection_count: number
    frame_width?: number
    frame_height?: number
  }
  vlm_review?: {
    model: string
    confirmed: boolean
    confidence?: number
    risk_level?: string
    description: string
    reason?: string
    scene_tags?: string[]
    latency_ms: number
    input_tokens: number
    output_tokens: number
  } | null
  visual_index?: AlertVisualIndex | null
  answer?: string
  evidence?: AlertEvidence
  human_feedback?: {
    verdict: string
    corrected_label?: string
    note?: string
    updated_at: number
  } | null
  search_score?: number
  search_reason?: string
  matched_snippet?: string
}

export type AlertStats = {
  screened: number
  vlm_reviewed: number
  vlm_filtered: number
  confirmed: number
  direct_confirmed: number
  rule_filtered: number
  false_positive_reduction_rate: number
  avg_vlm_latency_ms: number
  vlm_tokens_total: number
  pending: number
  human_confirmed: number
  human_false_positive: number
  human_ignored: number
  feedback_samples: number
  negative_memories: number
  by_stream: Record<string, number>
  by_risk: Record<string, number>
}

export type FeedbackSample = {
  id: string
  alert_id: string
  stream_id?: string | null
  stream_name?: string | null
  pipeline_id?: string
  algorithm_id?: string
  verdict: 'confirmed' | 'false_positive'
  source: 'human_triage' | 'auto_hard_negative'
  corrected_label?: string | null
  note?: string | null
  score?: number
  detections?: Detection[]
  vlm_description?: string | null
  vlm_reason?: string | null
  evidence?: AlertEvidence
  created: number
}

export type NegativeMemory = {
  id: string
  rule: string
  stream_id?: string | null
  stream_name?: string | null
  algorithm_id?: string | null
  alert_id?: string
  enabled: boolean
  created: number
}

export type DeviceChannel = {
  id: string
  token?: string
  name: string
  codec?: string
  width?: number
  height?: number
  fps?: number
  bitrate_kbps?: number
  rtsp_url?: string
  snapshot_url?: string
  ptz_supported?: boolean
  status?: string
  manufacturer?: string
  model?: string
  address?: string
}

export type Device = Entity & {
  protocol: 'onvif' | 'gb28181'
  status?: 'online' | 'offline' | 'pending' | 'error'
  region?: string
  manufacturer?: string
  model?: string
  firmware?: string
  endpoint?: string
  host?: string
  port?: number
  ip?: string
  username?: string
  password?: string
  has_password?: boolean
  media_url?: string
  ptz_url?: string
  transport?: string
  gb_device_id?: string
  node_id?: string
  channels?: DeviceChannel[]
  last_seen?: number
  created?: number
}

export type OnvifDiscovered = {
  endpoint_ref: string
  endpoint: string
  xaddrs: string[]
  host: string
  port: number
  name: string
  hardware?: string
  location?: string
  profiles?: string[]
}

export type Gb28181Config = {
  enabled: boolean
  ingress_node_id?: string
  sip_id: string
  sip_domain: string
  listen_host: string
  listen_port: number
  public_ip: string
  password?: string
  clear_password?: boolean
  has_password?: boolean
  rtp_port_start: number
  rtp_port_end: number
  media_server_rtsp_template: string
}

export type Gb28181Runtime = {
  enabled: boolean
  running: boolean
  transports?: string[]
  sip_id: string
  sip_domain: string
  listen_host: string
  listen_port: number
  public_ip: string
  online_devices: number
  total_devices: number
  active_sessions: number
}

export type Gb28181ConfigResponse = {
  config: Gb28181Config
  runtime: Gb28181Runtime | null
  sessions: {
    call_id: string
    device_id: string
    channel_id: string
    ssrc: string
    rtp_port: number
    transport?: string
    established: boolean
    packets: number
    bytes_received: number
  }[]
}

export type StreamSnapshot = {
  id: string
  running: boolean
  mode?: string
  analysis_mode?: AnalysisMode
  image?: string | null
  annotated?: boolean
  frame_width?: number
  frame_height?: number
  detections?: Detection[]
  score?: number
  latency_ms?: number
  engine?: string
  active_plugins?: string[]
  plugin_results?: Record<string, Record<string, unknown>>
  frames_sampled?: number
  frames_captured?: number
  video_fps?: number
  infer_fps?: number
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
  track_id?: number
  dwell_sec?: number
}

export type InferResult = {
  detections: Detection[]
  score: number
  engine?: string
  vendor?: string
  runtime_mode?: string
  runtime_provider?: string
  precision?: string
  latency_ms?: number
  frame_width?: number
  frame_height?: number
  annotated_image?: string
  [key: string]: unknown
}

export type PipelineRunResult = {
  run_id?: string
  pipeline_id?: string
  stream_id?: string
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
  stream_id?: string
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

export type WorkerDevice = {
  kind: string
  name: string
  free_mb: number
  total_mb?: number
  vendor?: string
  domestic?: boolean
}

export type Worker = {
  id: string
  url: string
  zone?: string
  devices: WorkerDevice[]
  load: number
  plugins: string[]
  seen: number
  disabled_until?: number
  active_streams?: number
  assigned_streams?: number
  max_streams?: number
  utilization?: number
  online?: boolean
  virtual?: boolean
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

export type EngineDescriptor = {
  id: string
  name: string
  category: 'cv_general' | 'cv_domestic' | 'llm_local' | 'llm_domestic' | 'llm_global' | 'custom'
  vendor: string
  domestic: boolean
  device_kinds?: string[]
  weight_exts?: string[]
  precisions?: string[]
  default_base_url?: string
  default_key_env?: string
  description: string
  disabled?: boolean
  runtime_status: 'native' | 'onnx_compat' | 'remote_ready' | 'sdk_ready' | 'unavailable' | 'offline'
}

export type EnginesResponse = {
  engines: EngineDescriptor[]
  devices: WorkerDevice[]
  ort_providers: string[]
  live_workers: number
}

export type PluginParamSpec = {
  type?: string
  default?: unknown
  label?: string
  description?: string
}

export type PluginInfo = {
  name: string
  title?: string
  category?: string
  description: string
  scene?: string
  outputs?: string[]
  supported_labels?: string[]
  default_vlm_prompt?: string
  recommended_sample?: string
  requires_base_model?: boolean
  version: string
  params_schema?: Record<string, PluginParamSpec>
  editable: boolean
  code: string
}

export type ClusterStreamSummary = {
  total_streams: number
  running_streams: number
  realtime_streams: number
  multiplexed_streams: number
  aggregate_fps: number
  by_node: Record<string, number>
  by_region: Record<string, number>
  by_engine: Record<string, number>
}

export type ClusterOverview = {
  nodes: Worker[]
  online_nodes: number
  total_nodes: number
  total_capacity: number
  real_online_nodes?: number
  virtual_nodes?: number
  real_streams?: number
  simulated_streams?: number
  real_running_streams?: number
  streams: ClusterStreamSummary
  accelerators: Record<string, number>
  shards: number
  hashing: string
}

export type ClusterBenchmarkResult = {
  target_streams: number
  registered_streams: number
  cluster_nodes: number
  route_ms: number
  register_ms: number
  query_ms: number
  rebalance_ms: number
  failover_migrated: number
  sample_page_total: number
  schedule_throughput_per_sec: number
  streams: ClusterStreamSummary
}

export type StreamPageResponse = {
  items: Stream[]
  total: number
  running_total: number
  page: number
  page_size: number
  summary: ClusterStreamSummary
}

export type SampleImage = {
  id: string
  name: string
  scene: string
  url: string
  prompt: string
}

export type SampleVideo = {
  id: string
  name: string
  scene: string
  url: string
  preview: string
}

export type SampleManifest = {
  images: SampleImage[]
  videos: SampleVideo[]
}

export type Hook = Entity & {
  url: string
  format: 'json' | 'dingtalk' | 'feishu' | 'wecom'
  events: string[]
  secret?: string
  has_secret?: boolean
  enabled?: boolean
  tenant_id?: string | null
  timeout_sec?: number
  max_attempts?: number
  headers?: Record<string, string>
  filters?: {
    stream_ids?: string[]
    regions?: string[]
    risk_levels?: string[]
    pipeline_ids?: string[]
    min_score?: number
  }
  created?: number
}

export type AppKey = Entity & {
  qps: number
  scopes: string[]
  tenant_id?: string | null
  disabled?: boolean
  has_secondary_key?: boolean
  secondary_expires_at?: number
  allowed_models?: string[]
  allowed_algorithms?: string[]
  allowed_kbs?: string[]
  allowed_pipelines?: string[]
  callback_id?: string
  applicant?: string
  key?: string
  created?: number
  rotated_at?: number
}

export type AppKeyRequest = {
  id: string
  name: string
  applicant: string
  contact?: string
  tenant_id?: string | null
  scopes: string[]
  qps: number
  reason?: string
  status: 'pending' | 'approved' | 'rejected'
  app_id?: string
  approved_scopes?: string[]
  approved_qps?: number
  key_unclaimed?: boolean
  claimed_at?: number
  reviewed_by?: string
  reviewed_at?: number
  reject_reason?: string
  created: number
}

export type AppUsageRow = {
  day: string
  scope: string
  requests: number
  errors_4xx: number
  errors_5xx: number
  rate_limited: number
  input_tokens: number
  output_tokens: number
}

export type AppUsageResponse = {
  app_id: string
  name?: string
  tenant_id?: string | null
  qps?: number
  daily: AppUsageRow[]
}

export type Delivery = {
  id: string
  webhook_id: string
  tenant_id?: string | null
  event: string
  status: 'pending' | 'delivered' | 'failed'
  attempts: number
  max_attempts?: number
  http_status?: number | null
  latency_ms?: number
  response_snippet?: string | null
  created: number
  error?: string
}

export type AuthUser = {
  username: string
  role: string
}

export type Metrics = Partial<
  Record<'algorithm' | 'chat' | 'embedding' | 'delivered' | 'failed' | 'alerts' | 'requests', number>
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

export class ApiError extends Error {
  status: number
  requestId?: string
  constructor(status: number, message: string, requestId?: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.requestId = requestId
  }
}

type InflightGet = {
  promise: Promise<unknown>
  controller: AbortController
  activeCallers: number
}

const inflightGets = new Map<string, InflightGet>()

function makeAbortError(): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException('The operation was aborted.', 'AbortError')
  }
  const err = new Error('The operation was aborted.')
  err.name = 'AbortError'
  return err
}

async function fetchJson<T>(
  path: string,
  url: string,
  body: unknown,
  signal: AbortSignal | undefined,
  method: string,
): Promise<T> {
  const response = await fetch(url, {
    signal,
    method,
    credentials: 'same-origin',
    body: body === undefined ? undefined : JSON.stringify(body),
    headers: {
      'Content-Type': 'application/json',
    },
  })
  const text = await response.text()
  if (!response.ok) {
    let error: string | undefined
    let reqId = response.headers.get('x-request-id') ?? undefined
    try {
      const parsed = JSON.parse(text)
      error = parsed.error?.message
      if (!reqId && typeof parsed.error?.request_id === 'string') {
        reqId = parsed.error.request_id
      }
    } catch {
      error = text.slice(0, 240)
    }
    const isLogin = path === '/api/v1/auth/login'
    throw new ApiError(
      response.status,
      response.status === 401
        ? isLogin
          ? '账号或密码错误'
          : '登录状态已失效，请重新登录'
        : error || response.statusText,
      reqId,
    )
  }
  return JSON.parse(text)
}

export async function request<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  method = body === undefined ? 'GET' : 'POST',
): Promise<T> {
  const url = path.startsWith('/') ? path : '/api/v1/' + path
  if (method !== 'GET' || body !== undefined) {
    return fetchJson<T>(path, url, body, signal, method)
  }
  if (signal?.aborted) {
    throw makeAbortError()
  }
  let entry = inflightGets.get(url)
  if (!entry) {
    const controller = new AbortController()
    const promise = fetchJson<T>(path, url, undefined, controller.signal, 'GET').finally(() => {
      if (inflightGets.get(url)?.controller === controller) {
        inflightGets.delete(url)
      }
    })
    entry = { promise, controller, activeCallers: 0 }
    inflightGets.set(url, entry)
  }
  entry.activeCallers += 1
  if (!signal) {
    try {
      return (await entry.promise) as T
    } finally {
      entry.activeCallers = Math.max(0, entry.activeCallers - 1)
    }
  }
  const shared = entry
  return new Promise<T>((resolve, reject) => {
    let settled = false
    const onAbort = () => {
      if (settled) return
      settled = true
      shared.activeCallers = Math.max(0, shared.activeCallers - 1)
      if (shared.activeCallers === 0) {
        shared.controller.abort()
      }
      reject(makeAbortError())
    }
    signal.addEventListener('abort', onAbort, { once: true })
    shared.promise.then(
      (val) => {
        if (settled) return
        settled = true
        signal.removeEventListener('abort', onAbort)
        shared.activeCallers = Math.max(0, shared.activeCallers - 1)
        resolve(val as T)
      },
      (err) => {
        if (settled) return
        settled = true
        signal.removeEventListener('abort', onAbort)
        shared.activeCallers = Math.max(0, shared.activeCallers - 1)
        reject(err)
      },
    )
  })
}

export function getAuthMe(signal?: AbortSignal) {
  return request<AuthUser>('/api/v1/auth/me', undefined, signal)
}

export function loginAdmin(username: string, password: string) {
  return request<
    AuthUser & {
      token: string
      token_type: string
      expires_at: number
      expires_in: number
    }
  >('/api/v1/auth/login', { username, password })
}

export function logoutAdmin() {
  return request<{ ok: boolean }>('/api/v1/auth/logout', {})
}

export function changeAdminPassword(old_password: string, new_password: string) {
  return request<{ ok: boolean }>('/api/v1/auth/password', { old_password, new_password })
}

export function applyAppKey(payload: {
  name: string
  applicant: string
  contact?: string
  tenant_id?: string
  scopes: string[]
  qps?: number
  reason?: string
}) {
  return request<{
    request_id: string
    claim_secret: string
    status: string
    message: string
  }>('/open/v1/apps/apply', payload)
}

export function claimAppKey(request_id: string, claim_secret: string) {
  return request<{
    request_id: string
    status: 'pending' | 'approved' | 'rejected' | 'claimed'
    app_id?: string
    name?: string
    tenant_id?: string
    scopes?: string[]
    qps?: number
    key?: string
    claimed?: boolean
    reject_reason?: string
    message?: string
  }>('/open/v1/apps/claim', { request_id, claim_secret })
}

export function listAppRequests(signal?: AbortSignal) {
  return request<AppKeyRequest[]>('app-requests', undefined, signal)
}

export function approveAppRequest(
  id: string,
  overrides?: {
    scopes?: string[]
    qps?: number
    tenant_id?: string
    note?: string
  },
) {
  return request<{ request: AppKeyRequest; app: AppKey }>(
    `app-requests/${encodeURIComponent(id)}/approve`,
    overrides ?? {},
  )
}

export function rejectAppRequest(id: string, reason?: string) {
  return request<AppKeyRequest>(`app-requests/${encodeURIComponent(id)}/reject`, { reason })
}

export function getAppUsage(id: string) {
  return request<AppUsageResponse>(`apps/${encodeURIComponent(id)}/usage`)
}

export function retryFailedDeliveries(webhook_id?: string, limit = 100) {
  return request<{ ok: boolean; retried: number }>('deliveries/retry-failed', {
    ...(webhook_id ? { webhook_id } : {}),
    limit,
  })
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

export function getStreamSnapshot(
  id: string,
  signal?: AbortSignal,
  raw = false,
  opts?: { includeImage?: boolean; maxWidth?: number; metaOnly?: boolean },
) {
  const sp = new URLSearchParams()
  if (raw) sp.set('raw', '1')
  if (opts?.includeImage === false) sp.set('include_image', 'false')
  if (opts?.maxWidth && opts.maxWidth > 0) sp.set('max_width', String(opts.maxWidth))
  if (opts?.metaOnly) sp.set('meta_only', 'true')
  const suffix = sp.toString() ? `?${sp.toString()}` : ''
  return request<StreamSnapshot>(`streams/${encodeURIComponent(id)}/snapshot${suffix}`, undefined, signal)
}

export function getEngines(signal?: AbortSignal) {
  return request<EnginesResponse>('engines', undefined, signal)
}

export function setEngineDisabled(id: string, disabled: boolean) {
  return request<{ id: string; disabled: boolean; affected_models: number }>(
    `engines/${encodeURIComponent(id)}/status`,
    { disabled },
  )
}

export function setModelDisabled(id: string, disabled: boolean) {
  return request<Model>(`models/${encodeURIComponent(id)}/status`, { disabled })
}

export async function listPlugins(signal?: AbortSignal): Promise<PluginInfo[]> {
  const res = await request<{ plugins: PluginInfo[] }>('plugins', undefined, signal)
  return res.plugins ?? []
}

export function savePlugin(name: string, code: string) {
  return request<{ plugin: PluginInfo; plugins: string[] }>(
    `plugins/${encodeURIComponent(name)}`,
    { code },
    undefined,
    'PUT',
  )
}

export function deletePlugin(name: string) {
  return request<{ deleted: string }>(
    `plugins/${encodeURIComponent(name)}`,
    undefined,
    undefined,
    'DELETE',
  )
}

export function getClusterOverview(signal?: AbortSignal) {
  return request<ClusterOverview>('cluster/overview', undefined, signal)
}

export function registerClusterNode(payload: {
  id?: string
  device_kind: string
  device_name?: string
  zone?: string
  max_streams?: number
}) {
  return request<Worker>('cluster/nodes', payload)
}

export function removeClusterNode(id: string) {
  return request<{ deleted: string; migrated: number }>(
    `cluster/nodes/${encodeURIComponent(id)}`,
    undefined,
    undefined,
    'DELETE',
  )
}

export function rebalanceCluster() {
  return request<{
    running_streams: number
    migrated_streams: number
    elapsed_ms: number
    streams: ClusterStreamSummary
  }>('cluster/rebalance', {})
}

export function runClusterBenchmark(payload: {
  streams: number
  nodes: number
  fps?: number
  keep?: boolean
}) {
  return request<ClusterBenchmarkResult>('cluster/benchmark', payload)
}

export function getStreamsPage(
  params: {
    page?: number
    page_size?: number
    q?: string
    status?: string
    node_id?: string
    region?: string
    engine?: string
  },
  signal?: AbortSignal,
) {
  const sp = new URLSearchParams()
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== '') sp.set(k, String(v))
  })
  return request<StreamPageResponse>(`streams/page?${sp.toString()}`, undefined, signal)
}

export function batchCreateStreams(payload: {
  count: number
  prefix?: string
  region?: string
  engine?: string
  algorithm_id?: string
  pipeline_id?: string
  auto_start?: boolean
  fps?: number
}) {
  return request<{ created: number; summary: ClusterStreamSummary }>('streams/batch', payload)
}

export function batchStreamAction(action: 'start' | 'stop' | 'clear_cluster', ids?: string[]) {
  return request<{ action: string; affected: number; summary: ClusterStreamSummary }>(
    'streams/batch-action',
    { action, ...(ids ? { ids } : {}) },
  )
}

export function listDevices(signal?: AbortSignal) {
  return request<Device[]>('devices', undefined, signal)
}

export function saveDevice(payload: Partial<Device> & { name: string; protocol: 'onvif' | 'gb28181' }) {
  return request<Device>('devices', payload)
}

export function deleteDevice(id: string) {
  return request<{ ok: boolean; deleted: string }>(
    `devices/${encodeURIComponent(id)}`,
    undefined,
    undefined,
    'DELETE',
  )
}

export function discoverOnvif(timeout = 2.5) {
  return request<{ devices: OnvifDiscovered[] }>('devices/onvif/discover', { timeout })
}

export function probeOnvif(payload: {
  device_id?: string
  endpoint?: string
  username?: string
  password?: string
  timeout?: number
}) {
  return request<Device & { channels: DeviceChannel[] }>('devices/onvif/probe', payload)
}

export function syncDevice(id: string) {
  return request<{ ok: boolean; device: Device }>(`devices/${encodeURIComponent(id)}/sync`, {})
}

export function bindDeviceChannels(
  id: string,
  payload: {
    channels?: string[]
    algorithm_id?: string
    pipeline_id?: string
    analysis_mode?: AnalysisMode
    engine_config?: EngineConfig
    plugins?: StreamPluginMount[]
    vlm_review?: VlmReviewConfig
    fps?: number
    threshold?: number
    cooldown?: number
    transport?: string
    auto_start?: boolean
  },
) {
  return request<{
    created: Stream[]
    count: number
    started: number
    start_errors: { stream_id: string; error: string }[]
  }>(`devices/${encodeURIComponent(id)}/channels/bind`, payload)
}

export function controlDevicePtz(
  id: string,
  payload: {
    action: 'up' | 'down' | 'left' | 'right' | 'zoom_in' | 'zoom_out' | 'stop' | 'goto_preset'
    channel_id?: string
    profile_token?: string
    speed?: number
    preset_token?: string
    preset_num?: number
  },
) {
  return request<{ ok: boolean }>(`devices/${encodeURIComponent(id)}/ptz`, payload)
}

export function getGb28181Config(signal?: AbortSignal) {
  return request<Gb28181ConfigResponse>('gb28181/config', undefined, signal)
}

export function updateGb28181Config(payload: Partial<Gb28181Config>) {
  return request<{ config: Gb28181Config; runtime: Gb28181Runtime | null }>(
    'gb28181/config',
    payload,
    undefined,
    'PUT',
  )
}

let sampleManifestPromise: Promise<SampleManifest> | null = null

export function getSampleManifest(): Promise<SampleManifest> {
  if (sampleManifestPromise) return sampleManifestPromise
  sampleManifestPromise = fetch('/samples/manifest.json')
    .then(async (res) => {
      if (!res.ok) {
        sampleManifestPromise = null
        return { images: [], videos: [] }
      }
      return (await res.json()) as SampleManifest
    })
    .catch(() => {
      sampleManifestPromise = null
      return { images: [], videos: [] }
    })
  return sampleManifestPromise
}

export async function fetchSampleAsBase64(url: string): Promise<{ dataUrl: string; base64: string }> {
  const res = await fetch(url)
  if (!res.ok) throw Error('样本加载失败')
  const blob = await res.blob()
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(Error('样本读取失败'))
    reader.readAsDataURL(blob)
  })
  return { dataUrl, base64: dataUrl.split(',')[1] ?? '' }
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

export function rotateAppKey(id: string, grace_period_sec = 86400) {
  return request<AppKey>(`apps/${id}/rotate`, { grace_period_sec })
}

export function pingNode(id: string) {
  return request<{ ok: boolean; node_id: string; latency_ms: number }>(`nodes/${id}/ping`, {})
}

export async function listWeights(signal?: AbortSignal): Promise<WeightFile[]> {
  const res = await request<{ weights: WeightFile[] }>('weights', undefined, signal)
  return res.weights ?? []
}

export async function uploadWeight(
  file: File,
  options?: {
    onProgress?: (pct: number, loaded: number, total: number) => void
    signal?: AbortSignal
  },
): Promise<WeightFile> {
  return new Promise<WeightFile>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/v1/weights?name=' + encodeURIComponent(file.name))
    xhr.withCredentials = true
    xhr.setRequestHeader('Content-Type', 'application/octet-stream')

    const onAbort = () => {
      xhr.abort()
      reject(new DOMException('上传已取消', 'AbortError'))
    }
    if (options?.signal) {
      if (options.signal.aborted) {
        reject(new DOMException('上传已取消', 'AbortError'))
        return
      }
      options.signal.addEventListener('abort', onAbort, { once: true })
    }

    const cleanup = () => {
      options?.signal?.removeEventListener('abort', onAbort)
    }

    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && e.total > 0) {
        const pct = Math.min(100, Math.round((e.loaded / e.total) * 100))
        options?.onProgress?.(pct, e.loaded, e.total)
      }
    }

    xhr.onerror = () => {
      cleanup()
      reject(Error('网络异常，权重上传失败'))
    }

    xhr.onabort = () => {
      cleanup()
      reject(new DOMException('上传已取消', 'AbortError'))
    }

    xhr.onload = () => {
      cleanup()
      const text = xhr.responseText || ''
      if (xhr.status < 200 || xhr.status >= 300) {
        let error: string | undefined
        try {
          error = JSON.parse(text).error?.message
        } catch {
          error = text.slice(0, 240)
        }
        reject(
          Error(xhr.status === 401 ? '登录状态已失效，请重新登录' : error || xhr.statusText || '上传失败'),
        )
        return
      }
      try {
        options?.onProgress?.(100, file.size, file.size)
        resolve(JSON.parse(text) as WeightFile)
      } catch {
        reject(Error('服务器返回格式异常'))
      }
    }

    xhr.send(file)
  })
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
  return request<JobRecord>('/api/v1/jobs', { pipeline_id, input })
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
  const path = protocol === 'anthropic' ? '/api/v1/messages' : '/api/v1/chat/completions'
  const res = await fetch(path, {
    method: 'POST',
    credentials: 'same-origin',
    signal,
    headers: {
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

export type BootstrapSummary = {
  counts: Record<string, number>
  nodes: Worker[]
  metrics: Record<string, number>
  streams_summary: ClusterStreamSummary
  recent_events: Log[]
  artifact_version: number
}

export function getBootstrap(signal?: AbortSignal) {
  return request<BootstrapSummary>('bootstrap', undefined, signal)
}

export async function loadSlice<K extends keyof Data>(
  keys: readonly K[],
  signal?: AbortSignal,
): Promise<Pick<Data, K>> {
  const pairs = await Promise.all(
    keys.map(async (k) => [k, await request<Data[typeof k]>(k, undefined, signal)] as const),
  )
  return Object.fromEntries(pairs) as Pick<Data, K>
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
  return loadSlice(keys, signal)
}

export type SystemLogEntry = {
  seq: number
  ts_ms: number
  ts: string
  level: string
  service: string
  target: string
  request_id?: string
  message: string
  fields?: Record<string, unknown>
}

export type SystemLogsResponse = {
  entries: SystemLogEntry[]
  total: number
  sources: string[]
  filter: string
  format: string
  file?: string | null
  warnings: string[]
}

export type LogLevelResponse = {
  filter: string
  format: string
  file?: string | null
  buffer_size: number
  workers: {
    id: string
    level?: string
    format?: string
    file?: string | null
    error?: string
  }[]
}

export function getSystemLogs(
  params: {
    source?: string
    level?: string
    request_id?: string
    target?: string
    q?: string
    since?: number
    limit?: number
  },
  signal?: AbortSignal,
) {
  const qs = new URLSearchParams()
  if (params.source) qs.set('source', params.source)
  if (params.level) qs.set('level', params.level)
  if (params.request_id) qs.set('request_id', params.request_id)
  if (params.target) qs.set('target', params.target)
  if (params.q) qs.set('q', params.q)
  if (params.since !== undefined) qs.set('since', String(params.since))
  if (params.limit !== undefined) qs.set('limit', String(params.limit))
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return request<SystemLogsResponse>(`logs${suffix}`, undefined, signal)
}

export function getLogLevel(signal?: AbortSignal) {
  return request<LogLevelResponse>('logs/level', undefined, signal)
}

export function setLogLevel(directive: string, apply_workers = true) {
  return request<{
    filter: string
    workers: { id: string; level: string; ok: boolean }[]
    warnings: string[]
  }>('logs/level', { directive, apply_workers }, undefined, 'PUT')
}

export function getDiagnostics(signal?: AbortSignal) {
  return request<Record<string, unknown>>('diagnostics', undefined, signal)
}

export async function streamSystemLogs(
  params: { level?: string; request_id?: string; q?: string },
  signal: AbortSignal,
  receive: (entry: SystemLogEntry) => void,
  opened: () => void,
) {
  const qs = new URLSearchParams()
  if (params.level) qs.set('level', params.level)
  if (params.request_id) qs.set('request_id', params.request_id)
  if (params.q) qs.set('q', params.q)
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  const res = await fetch(`/api/v1/logs/stream${suffix}`, {
    credentials: 'same-origin',
    signal,
  })
  if (!res.ok || !res.body) {
    throw new ApiError(res.status, res.statusText || 'Log SSE connection failed')
  }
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
          receive(JSON.parse(line.slice(5)) as SystemLogEntry)
        } catch {
          // ignore malformed SSE chunk
        }
      }
    }
  }
}

export async function eventStream(
  signal: AbortSignal,
  receive: (log: Log) => void,
  opened: () => void,
) {
  const res = await fetch('/api/v1/events/stream', {
    credentials: 'same-origin',
    signal,
  })
  if (!res.ok || !res.body) throw new ApiError(res.status, res.statusText || 'SSE connection failed')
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

export async function streamEvents(
  id: string,
  signal: AbortSignal,
  receive: (snap: StreamSnapshot) => void,
) {
  const res = await fetch(`/api/v1/streams/${encodeURIComponent(id)}/events`, {
    credentials: 'same-origin',
    signal,
  })
  if (!res.ok || !res.body) {
    throw new ApiError(res.status, res.statusText || 'Stream SSE connection failed')
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buf = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) return
    const lines = (buf + value).split('\n')
    buf = lines.pop()!
    for (const line of lines) {
      if (line.startsWith('data:')) {
        try {
          receive(JSON.parse(line.slice(5)) as StreamSnapshot)
        } catch {
          // ignore malformed SSE chunk
        }
      }
    }
  }
}

function findSequence(buf: Uint8Array, len: number, needle: number[], from = 0): number {
  const end = len - needle.length
  outer: for (let i = from; i <= end; i++) {
    for (let j = 0; j < needle.length; j++) {
      if (buf[i + j] !== needle[j]) continue outer
    }
    return i
  }
  return -1
}

const CRLF_CRLF = [13, 10, 13, 10]
const JPEG_SOI = [0xff, 0xd8]
const JPEG_EOI = [0xff, 0xd9]
const HEADER_DECODER = new TextDecoder('ascii')

export async function streamMjpeg(
  id: string,
  signal: AbortSignal,
  onFrame: (jpeg: Blob) => void,
  options?: { annotated?: boolean; quality?: number; maxWidth?: number; maxFps?: number },
) {
  const sp = new URLSearchParams()
  if (options?.annotated) sp.set('annotated', '1')
  if (options?.quality !== undefined) sp.set('quality', String(options.quality))
  if (options?.maxWidth !== undefined && options.maxWidth > 0) {
    sp.set('max_width', String(options.maxWidth))
  }
  if (options?.maxFps !== undefined && options.maxFps > 0) {
    sp.set('max_fps', String(options.maxFps))
  }
  const qs = sp.toString()
  const url = `/api/v1/streams/${encodeURIComponent(id)}/mjpeg${qs ? `?${qs}` : ''}`
  const res = await fetch(url, {
    credentials: 'same-origin',
    signal,
  })
  if (!res.ok || !res.body) {
    throw new ApiError(res.status, res.statusText || 'MJPEG stream connection failed')
  }
  const reader = res.body.getReader()
  let buf = new Uint8Array(65536)
  let len = 0
  const maxBuf = 8 * 1024 * 1024

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) return
      if (!value || value.length === 0) continue

      if (len + value.length > maxBuf) {
        // Guard against malformed streams without valid boundaries
        len = 0
      }
      if (len + value.length > buf.length) {
        let nextCap = buf.length
        while (nextCap < len + value.length) nextCap *= 2
        const next = new Uint8Array(Math.min(nextCap, maxBuf))
        next.set(buf.subarray(0, len))
        buf = next
      }
      buf.set(value, len)
      len += value.length

      // Drain all complete multipart JPEG frames currently in buffer
      while (len > 4) {
        const headerEnd = findSequence(buf, len, CRLF_CRLF, 0)
        if (headerEnd >= 0 && headerEnd < 1024) {
          const headerText = HEADER_DECODER.decode(buf.subarray(0, headerEnd))
          const match = /content-length:\s*(\d+)/i.exec(headerText)
          if (match) {
            const frameLen = Number(match[1])
            const bodyStart = headerEnd + 4
            const bodyEnd = bodyStart + frameLen
            if (frameLen > 0 && frameLen <= maxBuf) {
              if (len < bodyEnd) break
              const copy = buf.slice(bodyStart, bodyEnd)
              onFrame(new Blob([copy], { type: 'image/jpeg' }))
              let consume = bodyEnd
              if (consume + 2 <= len && buf[consume] === 13 && buf[consume + 1] === 10) {
                consume += 2
              }
              buf.copyWithin(0, consume, len)
              len -= consume
              continue
            }
          }
        }
        // Fallback: scan raw JPEG SOI..EOI markers when Content-Length is absent
        const soi = findSequence(buf, len, JPEG_SOI, 0)
        if (soi < 0) {
          len = 0
          break
        }
        const eoi = findSequence(buf, len, JPEG_EOI, soi + 2)
        if (eoi < 0) {
          if (soi > 0) {
            buf.copyWithin(0, soi, len)
            len -= soi
          }
          break
        }
        const copy = buf.slice(soi, eoi + 2)
        onFrame(new Blob([copy], { type: 'image/jpeg' }))
        const consume = eoi + 2
        buf.copyWithin(0, consume, len)
        len -= consume
      }
    }
  } finally {
    reader.releaseLock()
  }
}

export type StreamMuxSpec = {
  id: string
  max_width?: number
  max_fps?: number
  quality?: number
  annotated?: boolean
  include_frames?: boolean
}

const UTF8_DECODER = new TextDecoder('utf-8')

export async function streamMultiplex(
  streams: StreamMuxSpec[],
  signal: AbortSignal,
  onFrame: (streamId: string, jpeg: Blob) => void,
  onMeta: (streamId: string, snap: StreamSnapshot) => void,
) {
  const res = await fetch('/api/v1/streams/multiplex', {
    method: 'POST',
    credentials: 'same-origin',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ streams }),
    signal,
  })
  if (!res.ok || !res.body) {
    throw new ApiError(res.status, res.statusText || 'Multiplex stream connection failed')
  }
  const reader = res.body.getReader()
  let buf = new Uint8Array(65536)
  let len = 0
  const maxBuf = 16 * 1024 * 1024

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) return
      if (!value || value.length === 0) continue

      if (len + value.length > maxBuf) {
        len = 0
      }
      if (len + value.length > buf.length) {
        let nextCap = buf.length
        while (nextCap < len + value.length) nextCap *= 2
        const next = new Uint8Array(Math.min(nextCap, maxBuf))
        next.set(buf.subarray(0, len))
        buf = next
      }
      buf.set(value, len)
      len += value.length

      while (len >= 7) {
        const kind = buf[0]
        const idLen = (buf[1] << 8) | buf[2]
        const payloadLen =
          ((buf[3] << 24) | (buf[4] << 16) | (buf[5] << 8) | buf[6]) >>> 0
        const total = 7 + idLen + payloadLen
        if (total > maxBuf) {
          len = 0
          break
        }
        if (len < total) break

        if (kind === 1 && idLen > 0 && payloadLen > 0) {
          const sid = UTF8_DECODER.decode(buf.subarray(7, 7 + idLen))
          const copy = buf.slice(7 + idLen, total)
          onFrame(sid, new Blob([copy], { type: 'image/jpeg' }))
        } else if (kind === 2 && idLen > 0 && payloadLen > 0) {
          const sid = UTF8_DECODER.decode(buf.subarray(7, 7 + idLen))
          try {
            const snap = JSON.parse(
              UTF8_DECODER.decode(buf.subarray(7 + idLen, total)),
            ) as StreamSnapshot
            onMeta(sid, snap)
          } catch {
            // ignore malformed JSON packet
          }
        }
        buf.copyWithin(0, total, len)
        len -= total
      }
    }
  } finally {
    reader.releaseLock()
  }
}

type HubSubscriber = {
  subId: number
  streamId: string
  maxWidth: number
  maxFps: number
  quality: number
  includeFrames: boolean
  onFrame?: (blob: Blob) => void
  onMeta?: (snap: StreamSnapshot) => void
}

class StreamMuxHub {
  private nextSubId = 1
  private subs = new Map<number, HubSubscriber>()
  private lastMeta = new Map<string, StreamSnapshot>()
  private ctrl: AbortController | null = null
  private currentKey = ''
  private debounceTimer: number | undefined
  private retryTimer: number | undefined
  private retryResolve: (() => void) | null = null
  private connGen = 0

  subscribe(opts: Omit<HubSubscriber, 'subId'>): () => void {
    const subId = this.nextSubId++
    const entry: HubSubscriber = { subId, ...opts }
    this.subs.set(subId, entry)
    const cached = this.lastMeta.get(opts.streamId)
    if (cached && opts.onMeta) {
      opts.onMeta(cached)
    }
    this.scheduleSync()
    return () => {
      this.subs.delete(subId)
      if (![...this.subs.values()].some((s) => s.streamId === opts.streamId)) {
        this.lastMeta.delete(opts.streamId)
      }
      this.scheduleSync()
    }
  }

  private buildSpecs(): StreamMuxSpec[] {
    const merged = new Map<string, StreamMuxSpec>()
    for (const sub of this.subs.values()) {
      const prev = merged.get(sub.streamId)
      if (!prev) {
        merged.set(sub.streamId, {
          id: sub.streamId,
          max_width: sub.maxWidth,
          max_fps: sub.maxFps,
          quality: sub.quality,
          include_frames: sub.includeFrames,
        })
      } else {
        prev.max_width = Math.max(prev.max_width ?? 0, sub.maxWidth)
        prev.max_fps = Math.max(prev.max_fps ?? 1, sub.maxFps)
        prev.quality = Math.max(prev.quality ?? 40, sub.quality)
        prev.include_frames = Boolean(prev.include_frames || sub.includeFrames)
      }
    }
    return [...merged.values()].sort((a, b) => a.id.localeCompare(b.id))
  }

  private scheduleSync() {
    if (this.debounceTimer !== undefined) {
      clearTimeout(this.debounceTimer)
    }
    this.debounceTimer = window.setTimeout(() => {
      this.debounceTimer = undefined
      this.sync()
    }, 40)
  }

  private teardown() {
    this.connGen++
    if (this.retryTimer !== undefined) {
      clearTimeout(this.retryTimer)
      this.retryTimer = undefined
    }
    // Resolve any runLoop currently parked on the reconnect backoff so it exits promptly.
    this.retryResolve?.()
    this.retryResolve = null
    if (this.ctrl) {
      this.ctrl.abort()
      this.ctrl = null
    }
    this.currentKey = ''
  }

  private sync() {
    const specs = this.buildSpecs()
    if (specs.length === 0) {
      this.teardown()
      return
    }
    const key = JSON.stringify(specs)
    if (key === this.currentKey && this.ctrl && !this.ctrl.signal.aborted) {
      return
    }
    this.teardown()
    this.currentKey = key
    const gen = this.connGen
    const ctrl = new AbortController()
    this.ctrl = ctrl

    const runLoop = async () => {
      while (!ctrl.signal.aborted && this.connGen === gen) {
        try {
          await streamMultiplex(
            specs,
            ctrl.signal,
            (sid, blob) => {
              if (ctrl.signal.aborted) return
              for (const sub of this.subs.values()) {
                if (sub.streamId === sid && sub.onFrame) sub.onFrame(blob)
              }
            },
            (sid, snap) => {
              if (ctrl.signal.aborted) return
              this.lastMeta.set(sid, snap)
              for (const sub of this.subs.values()) {
                if (sub.streamId === sid && sub.onMeta) sub.onMeta(snap)
              }
            },
          )
        } catch (err) {
          if (ctrl.signal.aborted || this.connGen !== gen) return
          if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
            return
          }
        }
        if (ctrl.signal.aborted || this.connGen !== gen) return
        await new Promise<void>((resolve) => {
          this.retryResolve = resolve
          this.retryTimer = window.setTimeout(() => {
            this.retryTimer = undefined
            this.retryResolve = null
            resolve()
          }, 500)
        })
      }
    }
    void runLoop()
  }
}

export const streamMuxHub = new StreamMuxHub()

// --- Alerts, Evidence, Semantic Search & Data Flywheel ---

const evidenceCache = new Map<string, string>()

export async function fetchEvidenceUrl(path: string, signal?: AbortSignal): Promise<string> {
  const cached = evidenceCache.get(path)
  if (cached) return cached
  const res = await fetch(path, {
    credentials: 'same-origin',
    signal,
  })
  if (!res.ok) throw new ApiError(res.status, 'Failed to load evidence image')
  const blob = await res.blob()
  const url = URL.createObjectURL(blob)
  if (evidenceCache.size > 180) {
    const firstKey = evidenceCache.keys().next().value
    if (firstKey) {
      const old = evidenceCache.get(firstKey)
      if (old) URL.revokeObjectURL(old)
      evidenceCache.delete(firstKey)
    }
  }
  evidenceCache.set(path, url)
  return url
}

export function listAlerts(
  params?: {
    status?: string
    triage_result?: string
    stream_id?: string
    pipeline_id?: string
    risk_level?: string
    q?: string
    page?: number
    page_size?: number
  },
  signal?: AbortSignal,
) {
  const sp = new URLSearchParams()
  if (params?.status) sp.set('status', params.status)
  if (params?.triage_result) sp.set('triage_result', params.triage_result)
  if (params?.stream_id) sp.set('stream_id', params.stream_id)
  if (params?.pipeline_id) sp.set('pipeline_id', params.pipeline_id)
  if (params?.risk_level) sp.set('risk_level', params.risk_level)
  if (params?.q) sp.set('q', params.q)
  if (params?.page) sp.set('page', String(params.page))
  if (params?.page_size) sp.set('page_size', String(params.page_size))
  const qs = sp.toString()
  return request<{ items: AlertRecord[]; total: number; page: number; page_size: number }>(
    `alerts${qs ? `?${qs}` : ''}`,
    undefined,
    signal,
  )
}

export function getAlertStats(signal?: AbortSignal) {
  return request<AlertStats>('alerts/stats', undefined, signal)
}

export function triageAlert(
  id: string,
  body: {
    verdict: 'confirmed' | 'false_positive' | 'ignored' | 'pending'
    corrected_label?: string
    note?: string
    add_to_negative_memory?: boolean
  },
) {
  return request<AlertRecord>(`alerts/${encodeURIComponent(id)}/triage`, body)
}

export function batchTriageAlerts(body: {
  ids: string[]
  verdict: 'confirmed' | 'false_positive' | 'ignored' | 'pending'
  note?: string
}) {
  return request<{ ok: boolean; updated: number }>('alerts/batch-triage', body)
}

export function searchAlertsSemantic(
  body: {
    query?: string
    image?: string
    source_alert_id?: string
    top_k?: number
    stream_id?: string
    triage_result?: string
    status?: string
    rerank?: boolean
  },
  signal?: AbortSignal,
) {
  return request<{
    query: string
    source_alert_id?: string | null
    search_mode?: AlertSearchMode
    rerank_model?: string | null
    latency_ms?: number
    visual_indexed?: number
    image_indexed?: number
    total: number
    items: AlertRecord[]
  }>('alerts/search', body, signal)
}

export type ReindexAlertVisualsResponse = {
  ok: boolean
  processed: number
  updated: number
  skipped: number
  failed: number
  latency_ms?: number
  vlm_queued?: number
}

export function reindexAlertVisuals(
  body?: { force?: boolean; limit?: number },
  signal?: AbortSignal,
) {
  return request<ReindexAlertVisualsResponse>(
    'alerts/reindex',
    body ?? {},
    signal,
    'POST',
  )
}

export function listFeedbackSamples(params?: {
  verdict?: string
  source?: string
  stream_id?: string
  page?: number
  page_size?: number
}) {
  const sp = new URLSearchParams()
  if (params?.verdict) sp.set('verdict', params.verdict)
  if (params?.source) sp.set('source', params.source)
  if (params?.stream_id) sp.set('stream_id', params.stream_id)
  if (params?.page) sp.set('page', String(params.page))
  if (params?.page_size) sp.set('page_size', String(params.page_size))
  const qs = sp.toString()
  return request<{ items: FeedbackSample[]; total: number; page: number; page_size: number }>(
    `flywheel/samples${qs ? `?${qs}` : ''}`,
  )
}

export function deleteFeedbackSample(id: string) {
  return request<{ ok: boolean; deleted: boolean }>(
    `flywheel/samples/${encodeURIComponent(id)}`,
    undefined,
    undefined,
    'DELETE',
  )
}

export function listNegativeMemories() {
  return request<{ items: NegativeMemory[]; total: number }>('flywheel/memories')
}

export function upsertNegativeMemory(body: {
  id?: string
  rule: string
  stream_id?: string | null
  algorithm_id?: string | null
  enabled?: boolean
}) {
  return request<NegativeMemory>('flywheel/memories', body)
}

export function deleteNegativeMemory(id: string) {
  return request<{ ok: boolean; deleted: boolean }>(
    `flywheel/memories/${encodeURIComponent(id)}`,
    undefined,
    undefined,
    'DELETE',
  )
}

export async function downloadFlywheelExport(
  format: 'yolo' | 'coco' | 'vlm_jsonl',
  verdict?: string,
) {
  const sp = new URLSearchParams({ format })
  if (verdict) sp.set('verdict', verdict)
  const res = await fetch(`/api/v1/flywheel/export?${sp.toString()}`, {
    credentials: 'same-origin',
  })
  if (!res.ok) throw new ApiError(res.status, '导出失败')
  const blob = await res.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `omni-flywheel-${format}.zip`
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}
