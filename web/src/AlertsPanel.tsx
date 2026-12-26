import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Eye,
  EyeOff,
  Image as ImageIcon,
  ImagePlus,
  Layers,
  LoaderCircle,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
  XCircle,
  ZoomIn,
} from 'lucide-react'
import {
  batchTriageAlerts,
  fetchEvidenceUrl,
  getAlertStats,
  listAlerts,
  reindexAlertVisuals,
  searchAlertsSemantic,
  triageAlert,
  type AlertPersonAttribute,
  type AlertRecord,
  type AlertSearchMode,
  type AlertStats,
} from './api'
import {
  DEFAULT_OVERLAY_OPTIONS,
  DetectionOverlay,
  enrichDetections,
  localizeLabel,
} from './DetectionOverlay'
import { Pagination } from './Pagination'
import {
  Badge,
  CollapsibleSection,
  CopyButton,
  Drawer,
  Empty,
  FilterBar,
  ImageLightbox,
  MetricStrip,
  PageHeader,
  relativeTime,
  StatusDot,
  time,
  useConsole,
} from './ui'

export function EvidenceImg({
  src,
  alt,
  className,
  style,
  onClick,
  onImageLoad,
}: {
  src?: string
  alt: string
  className?: string
  style?: React.CSSProperties
  onClick?: (resolvedUrl: string) => void
  onImageLoad?: (size: { width: number; height: number }) => void
}) {
  const [blobUrl, setBlobUrl] = useState<string>()
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!src) {
      setBlobUrl(undefined)
      setFailed(false)
      return
    }
    const ctrl = new AbortController()
    setBlobUrl(undefined)
    setFailed(false)
    fetchEvidenceUrl(src, ctrl.signal)
      .then((u) => {
        if (!ctrl.signal.aborted) setBlobUrl(u)
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setFailed(true)
      })
    return () => ctrl.abort()
  }, [src])

  if (!src || failed) {
    return (
      <div
        className={className}
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          background: 'var(--surface-2, rgba(148,163,184,0.12))',
          color: 'var(--muted)',
          fontSize: 12,
          gap: 6,
          ...style,
        }}
      >
        <ImageIcon size={16} />
        <span>无抓拍图</span>
      </div>
    )
  }

  if (!blobUrl) {
    return (
      <div
        className={`skeleton-box ${className ?? ''}`}
        aria-label="正在加载证据图"
        style={{
          borderRadius: style?.borderRadius ?? 0,
          ...style,
        }}
      />
    )
  }

  return (
    <img
      src={blobUrl}
      alt={alt}
      className={className}
      style={{
        cursor: onClick ? 'zoom-in' : style?.cursor,
        ...style,
      }}
      onClick={onClick ? () => onClick(blobUrl) : undefined}
      onLoad={(e) => {
        if (onImageLoad && e.currentTarget.naturalWidth > 0 && e.currentTarget.naturalHeight > 0) {
          onImageLoad({
            width: e.currentTarget.naturalWidth,
            height: e.currentTarget.naturalHeight,
          })
        }
      }}
    />
  )
}

const TRIAGE_BADGE: Record<
  AlertRecord['triage_result'],
  { label: string; tone: 'danger' | 'success' | 'warning' | 'info' | 'neutral' }
> = {
  confirmed: { label: 'VLM 确认真警', tone: 'danger' },
  filtered: { label: 'VLM 拦截误报', tone: 'success' },
  direct_confirmed: { label: '高置信直出', tone: 'warning' },
  rule_filtered: { label: '规则过滤', tone: 'neutral' },
  screened: { label: '小模型初筛', tone: 'info' },
}

const ROUTE_LABEL: Record<string, string> = {
  small_only: '小模型直接告警',
  large_only: '纯大模型巡检',
  always_vlm: '全量 VLM 复核',
  gray_zone_vlm: '灰区 VLM 复核',
  gray_zone_direct: '高置信直出',
  gray_zone_drop: '低分规则过滤',
  label_vlm: '指定类别复核',
  label_direct: '非复核类直出',
}

const MODE_LABEL: Record<string, string> = {
  small_only: '仅小模型',
  hybrid: '大小模型协同',
  large_only: '仅大模型',
}

const DECISION_LABEL: Record<string, string> = {
  vlm_veto: '一票否决',
  vlm_enhance: '语义增强',
  consensus: '联合置信度',
}

const SEARCH_MODE_META: Record<string, { label: string; tone: 'indigo' | 'info' | 'neutral' }> = {
  visual_hybrid: { label: '视觉特征混合检索', tone: 'indigo' },
  llm_rerank: { label: '语义重排', tone: 'indigo' },
  lexical_hybrid: { label: '词法混合', tone: 'neutral' },
  image_similarity: { label: '以图搜图', tone: 'info' },
}

const MAX_UPLOAD_IMAGE_BYTES = 8 * 1024 * 1024

type ImageSearchState =
  | { kind: 'upload'; name: string; dataUrl: string }
  | { kind: 'alert'; alertId: string; label: string; previewUrl?: string }

function formatLatencyMs(ms: number): string {
  const rounded = Math.round(ms * 10) / 10
  return `${Number.isInteger(rounded) ? rounded : rounded.toFixed(1)} ms`
}

function uniqueTags(tags?: string[], limit?: number): string[] {
  if (!tags?.length) return []
  const seen = new Set<string>()
  const out: string[] = []
  for (const raw of tags) {
    const t = raw.trim()
    if (!t || seen.has(t)) continue
    seen.add(t)
    out.push(t)
    if (limit !== undefined && out.length >= limit) break
  }
  return out
}

const GENERIC_PERSON_TAGS = new Set(['人', '人员', '人物', '行人', '人类', 'person'])
const OVERLY_GENERIC_TAGS = new Set([
  ...GENERIC_PERSON_TAGS,
  '目标',
  '物体',
  '画面',
  '场景',
  'object',
])
const COLOR_WORDS = /(?:白|黑|灰|红|蓝|绿|黄|橙|棕|紫|粉|青|米|浅|深|花)/
const APPAREL_WORDS =
  /(?:上衣|下装|衣服|外套|衬衫|卫衣|毛衣|夹克|裙子|长裙|短裙|裤子|短裤|牛仔裤|西装|制服|背心|反光衣|安全帽|帽子|鞋子|帽|鞋|^[白黑灰红蓝绿黄橙棕紫粉青]衣$|^[白黑灰红蓝绿黄橙棕紫粉青]裤$)/
const GENDER_WORDS =
  /(?:女孩|男孩|女生|男生|女性|男性|女子|男子|女人|男人|女士|男士|少女|少年|儿童|小孩|老人)/
const ACTION_WORDS =
  /(?:手持|拿着|手拿|拿手机|玩手机|看手机|打电话|背背包|背着|拎包|拉行李箱|携带|佩戴|戴着|未戴|未穿|站立|站在|坐着|行走|奔跑|蹲下|俯身|挥手|摔倒|跌倒|抽烟|吸烟)/

function visualTagPriority(tag: string): number {
  if (OVERLY_GENERIC_TAGS.has(tag.toLowerCase())) return 3
  if (
    (COLOR_WORDS.test(tag) && APPAREL_WORDS.test(tag)) ||
    GENDER_WORDS.test(tag) ||
    ACTION_WORDS.test(tag)
  ) {
    return 0
  }
  if (COLOR_WORDS.test(tag) || APPAREL_WORDS.test(tag)) return 1
  return 2
}

function visualTagGroupKey(tag: string): string | null {
  if (GENERIC_PERSON_TAGS.has(tag.toLowerCase())) return 'generic:person'
  const upperMatch = tag.match(/^(白|黑|灰|红|蓝|绿|黄|橙|棕|紫|粉|青)色?(?:上衣|衣服|衣)$/)
  if (upperMatch) return `garment:upper:${upperMatch[1]}`
  const lowerMatch = tag.match(/^(白|黑|灰|红|蓝|绿|黄|橙|棕|紫|粉|青)色?(?:下装|裤子|裤)$/)
  if (lowerMatch) return `garment:lower:${lowerMatch[1]}`
  if (/^(?:手持手机|拿手机|拿着手机|手拿手机)$/.test(tag)) return 'action:phone'
  return null
}

function pickCardVisualTags(tags?: string[], limit = 3): string[] {
  const deduped = uniqueTags(tags)
  if (!deduped.length) return []

  const ranked = deduped
    .map((tag, index) => ({ tag, index, priority: visualTagPriority(tag) }))
    .sort((a, b) => a.priority - b.priority || a.index - b.index)

  const out: string[] = []
  const seenGroups = new Set<string>()
  for (const item of ranked) {
    const group = visualTagGroupKey(item.tag)
    if (group && seenGroups.has(group)) continue
    if (group) seenGroups.add(group)
    out.push(item.tag)
    if (out.length >= limit) break
  }
  return out
}

function formatPersonAttr(attr: AlertPersonAttribute): string {
  const parts: string[] = []
  if (attr.upper_color) parts.push(`${attr.upper_color}上衣`)
  if (attr.lower_color) parts.push(`${attr.lower_color}下装`)
  if (attr.has_phone) parts.push('手持手机')
  if (attr.has_bag) parts.push('携带包具')
  return parts.join(' · ')
}

const STATUS_BADGE: Record<
  AlertRecord['status'],
  { label: string; tone: 'danger' | 'success' | 'warning' | 'info' | 'neutral' }
> = {
  pending: { label: '待人工处置', tone: 'warning' },
  confirmed: { label: '人工确认真警', tone: 'danger' },
  false_positive: { label: '人工标为误报', tone: 'success' },
  ignored: { label: '已忽略', tone: 'neutral' },
  auto_filtered: { label: '自动拦截归档', tone: 'info' },
}

const STATUS_FILTERS: readonly { value: string; label: string }[] = [
  { value: '', label: '全部' },
  { value: 'pending', label: '待人工处置' },
  { value: 'confirmed', label: '已人工确认' },
  { value: 'false_positive', label: '已标误报' },
  { value: 'ignored', label: '已忽略' },
]

const TRIAGE_FILTERS: readonly { value: string; label: string }[] = [
  { value: '', label: '全部' },
  { value: 'confirmed', label: 'VLM 确认真警' },
  { value: 'direct_confirmed', label: '高置信直出' },
  { value: 'filtered', label: 'VLM 过滤' },
]

const LABEL_PRESETS: readonly { value: string; zh: string }[] = [
  { value: 'no_helmet', zh: '未戴安全帽' },
  { value: 'no_vest', zh: '未穿反光衣' },
  { value: 'fire', zh: '明火' },
  { value: 'smoke', zh: '烟雾' },
  { value: 'person', zh: '人员入侵' },
  { value: 'car', zh: '异常车辆' },
  { value: 'defect', zh: '表面缺陷' },
  { value: 'helmet_ok', zh: '已戴安全帽' },
]

type LightboxState = {
  src: string
  alt: string
  title?: string
  altSrc?: string
  altLabel?: string
  origLabel?: string
}

function readDeepLinkAlertId(): string {
  const hash = window.location.hash.replace(/^#/, '')
  if (!hash.startsWith('alerts/')) return ''
  return decodeURIComponent(hash.slice('alerts/'.length)).trim()
}

export default function AlertsPanel() {
  const { data, notice, navigate, confirm } = useConsole()
  const [items, setItems] = useState<AlertRecord[]>([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(12)
  const [loading, setLoading] = useState(true)
  const [listError, setListError] = useState('')
  const [resultMeta, setResultMeta] = useState<{
    status: 'loading' | 'success' | 'error'
    queryKey: string
    reqSeq: number
  }>({ status: 'loading', queryKey: '', reqSeq: 0 })
  const [stats, setStats] = useState<AlertStats>()
  const [statsLoading, setStatsLoading] = useState(true)
  const [statsError, setStatsError] = useState('')

  const [statusFilter, setStatusFilter] = useState<string>('')
  const [triageFilter, setTriageFilter] = useState<string>('')
  const [streamFilter, setStreamFilter] = useState<string>('')

  // Semantic search ("以文搜图 / 以文搜告警") & image-to-image search ("以图搜图")
  const [searchInput, setSearchInput] = useState('')
  const [semanticQuery, setSemanticQuery] = useState('')
  const [semanticActive, setSemanticActive] = useState(false)
  const [imageSearch, setImageSearch] = useState<ImageSearchState | null>(null)
  const [semanticMode, setSemanticMode] = useState<AlertSearchMode | null>(null)
  const [semanticLatencyMs, setSemanticLatencyMs] = useState<number | null>(null)
  const [semanticVisualIndexed, setSemanticVisualIndexed] = useState<number | null>(null)
  const [semanticImageIndexed, setSemanticImageIndexed] = useState<number | null>(null)
  const [reindexing, setReindexing] = useState(false)
  const imageFileInputRef = useRef<HTMLInputElement>(null)

  // Detail drawer & triage form
  const [selected, setSelected] = useState<AlertRecord | null>(null)
  const [evidenceTab, setEvidenceTab] = useState<'full' | 'annotated' | 'strip' | 'crops'>('full')
  const [showOverlayBoxes, setShowOverlayBoxes] = useState(true)
  const [hoveredDetKey, setHoveredDetKey] = useState<string | null>(null)
  const [showAllDets, setShowAllDets] = useState(false)
  const [naturalSize, setNaturalSize] = useState<{ width: number; height: number } | null>(null)
  const [correctedLabel, setCorrectedLabel] = useState('')
  const [note, setNote] = useState('')
  const [addMemory, setAddMemory] = useState(true)
  const [autoAdvance, setAutoAdvance] = useState(true)

  // Per-alert submitting lock & batch lock
  const [submittingIds, setSubmittingIds] = useState<Set<string>>(new Set())
  const [submittingAction, setSubmittingAction] = useState<
    Record<string, 'confirmed' | 'false_positive' | 'ignored'>
  >({})
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set())
  const [batchBusy, setBatchBusy] = useState(false)

  // Fullscreen image lightbox
  const [lightbox, setLightbox] = useState<LightboxState | null>(null)

  const listTopRef = useRef<HTMLDivElement>(null)
  const reqSeqRef = useRef(0)
  const statsSeqRef = useRef(0)
  const statsAbortRef = useRef<AbortController | null>(null)
  const reindexAbortRef = useRef<AbortController | null>(null)
  const drawerSessionRef = useRef(0)
  const selectedIdRef = useRef<string | null>(null)
  const deepLinkHandledRef = useRef(false)
  const latestQueryKeyRef = useRef('')
  const latestItemsRef = useRef<AlertRecord[]>([])

  const imageSearchKey = imageSearch
    ? imageSearch.kind === 'alert'
      ? `alert:${imageSearch.alertId}`
      : `upload:${imageSearch.name}:${imageSearch.dataUrl.length}`
    : ''
  const isSearchActive = semanticActive || Boolean(imageSearch)

  const currentQueryKey = useMemo(
    () =>
      imageSearch
        ? `image|${imageSearchKey}|${semanticQuery}|${statusFilter}|${triageFilter}|${streamFilter}`
        : semanticActive && semanticQuery
          ? `semantic|${semanticQuery}|${statusFilter}|${triageFilter}|${streamFilter}`
          : `standard|${page}|${pageSize}|${statusFilter}|${triageFilter}|${streamFilter}`,
    [
      imageSearch,
      imageSearchKey,
      semanticActive,
      semanticQuery,
      statusFilter,
      triageFilter,
      streamFilter,
      page,
      pageSize,
    ],
  )
  latestQueryKeyRef.current = currentQueryKey
  latestItemsRef.current = items
  selectedIdRef.current = selected?.id ?? null

  const searching = isSearchActive && loading
  const listReady =
    !loading &&
    !listError &&
    resultMeta.status === 'success' &&
    resultMeta.queryKey === currentQueryKey &&
    resultMeta.reqSeq === reqSeqRef.current

  const openDetail = useCallback((alert: AlertRecord) => {
    drawerSessionRef.current += 1
    selectedIdRef.current = alert.id
    setSelected(alert)
    setCorrectedLabel(alert.human_feedback?.corrected_label ?? '')
    setNote(alert.human_feedback?.note ?? '')
    setAddMemory(true)
    setHoveredDetKey(null)
    setShowAllDets(false)
    setNaturalSize(null)
    const hasInteractiveBoxes =
      Boolean(alert.evidence?.full) &&
      (alert.small_model.detections ?? []).some((d) => Array.isArray(d.box) && d.box.length >= 4)
    if (hasInteractiveBoxes) {
      setEvidenceTab('full')
      setShowOverlayBoxes(true)
    } else if (alert.evidence?.annotated) {
      setEvidenceTab('annotated')
      setShowOverlayBoxes(true)
    } else if (alert.evidence?.full) {
      setEvidenceTab('full')
      setShowOverlayBoxes(false)
    } else if (alert.evidence?.strip) {
      setEvidenceTab('strip')
    } else {
      setEvidenceTab('crops')
    }
  }, [])

  const closeDetail = useCallback(() => {
    drawerSessionRef.current += 1
    selectedIdRef.current = null
    setSelected(null)
  }, [])

  const refreshStatsOnly = useCallback(async () => {
    const seq = ++statsSeqRef.current
    statsAbortRef.current?.abort()
    const ctrl = new AbortController()
    statsAbortRef.current = ctrl
    setStatsLoading(true)
    try {
      const nextStats = await getAlertStats(ctrl.signal)
      if (seq !== statsSeqRef.current) return
      setStats(nextStats)
      setStatsError('')
    } catch (e) {
      if (seq !== statsSeqRef.current || ctrl.signal.aborted) return
      setStatsError(e instanceof Error ? e.message : '加载告警统计失败')
    } finally {
      if (seq === statsSeqRef.current) setStatsLoading(false)
    }
  }, [])

  // Abort list requests when query/filters/page change or the component unmounts.
  const listAbortRef = useRef<AbortController | null>(null)
  const abortListRequest = useCallback(() => {
    listAbortRef.current?.abort()
    listAbortRef.current = null
  }, [])

  const loadStandardList = useCallback(async () => {
    const queryKey = `standard|${page}|${pageSize}|${statusFilter}|${triageFilter}|${streamFilter}`
    const seq = ++reqSeqRef.current
    abortListRequest()
    const ctrl = new AbortController()
    listAbortRef.current = ctrl
    setCheckedIds(new Set())
    setLoading(true)
    setListError('')
    setResultMeta({ status: 'loading', queryKey, reqSeq: seq })
    try {
      const listRes = await listAlerts(
        {
          status: statusFilter || undefined,
          triage_result: triageFilter || undefined,
          stream_id: streamFilter || undefined,
          page,
          page_size: pageSize,
        },
        ctrl.signal,
      )
      if (seq !== reqSeqRef.current) return
      setItems(listRes.items)
      setTotal(listRes.total)
      setListError('')
      setCheckedIds(new Set())
      setResultMeta({ status: 'success', queryKey, reqSeq: seq })
    } catch (e) {
      if (seq !== reqSeqRef.current || ctrl.signal.aborted) return
      const msg = e instanceof Error ? e.message : '加载告警列表失败'
      setItems([])
      setTotal(0)
      setCheckedIds(new Set())
      setListError(msg)
      setResultMeta({ status: 'error', queryKey, reqSeq: seq })
      notice(msg, 'error')
    } finally {
      if (seq === reqSeqRef.current) setLoading(false)
    }
  }, [statusFilter, triageFilter, streamFilter, page, pageSize, notice, abortListRequest])

  const loadSemanticList = useCallback(
    async (queryText: string) => {
      const q = queryText.trim()
      if (!q) {
        setSemanticActive(false)
        setSemanticQuery('')
        return
      }
      const queryKey = `semantic|${q}|${statusFilter}|${triageFilter}|${streamFilter}`
      const seq = ++reqSeqRef.current
      abortListRequest()
      const ctrl = new AbortController()
      listAbortRef.current = ctrl
      setCheckedIds(new Set())
      setLoading(true)
      setListError('')
      setResultMeta({ status: 'loading', queryKey, reqSeq: seq })
      try {
        const res = await searchAlertsSemantic(
          {
            query: q,
            top_k: 48,
            stream_id: streamFilter || undefined,
            triage_result: triageFilter || undefined,
            status: statusFilter || undefined,
          },
          ctrl.signal,
        )
        if (seq !== reqSeqRef.current) return
        setItems(res.items)
        setTotal(res.total)
        setSemanticMode(res.search_mode ?? null)
        setSemanticLatencyMs(typeof res.latency_ms === 'number' ? res.latency_ms : null)
        setSemanticVisualIndexed(
          typeof res.visual_indexed === 'number' ? res.visual_indexed : null,
        )
        setSemanticImageIndexed(
          typeof res.image_indexed === 'number' ? res.image_indexed : null,
        )
        setListError('')
        setCheckedIds(new Set())
        setResultMeta({ status: 'success', queryKey, reqSeq: seq })
      } catch (err) {
        if (seq !== reqSeqRef.current || ctrl.signal.aborted) return
        const msg = err instanceof Error ? err.message : '语义检索失败'
        setItems([])
        setTotal(0)
        setSemanticMode(null)
        setSemanticLatencyMs(null)
        setSemanticVisualIndexed(null)
        setSemanticImageIndexed(null)
        setCheckedIds(new Set())
        setListError(msg)
        setResultMeta({ status: 'error', queryKey, reqSeq: seq })
        notice(msg, 'error')
      } finally {
        if (seq === reqSeqRef.current) setLoading(false)
      }
    },
    [streamFilter, triageFilter, statusFilter, notice, abortListRequest],
  )

  const loadImageSearchList = useCallback(
    async (target: ImageSearchState, queryText: string) => {
      const q = queryText.trim()
      const key =
        target.kind === 'alert'
          ? `alert:${target.alertId}`
          : `upload:${target.name}:${target.dataUrl.length}`
      const queryKey = `image|${key}|${q}|${statusFilter}|${triageFilter}|${streamFilter}`
      const seq = ++reqSeqRef.current
      abortListRequest()
      const ctrl = new AbortController()
      listAbortRef.current = ctrl
      setCheckedIds(new Set())
      setLoading(true)
      setListError('')
      setResultMeta({ status: 'loading', queryKey, reqSeq: seq })
      try {
        const res = await searchAlertsSemantic(
          {
            query: q || undefined,
            image: target.kind === 'upload' ? target.dataUrl : undefined,
            source_alert_id: target.kind === 'alert' ? target.alertId : undefined,
            top_k: 48,
            stream_id: streamFilter || undefined,
            triage_result: triageFilter || undefined,
            status: statusFilter || undefined,
          },
          ctrl.signal,
        )
        if (seq !== reqSeqRef.current) return
        setItems(res.items)
        setTotal(res.total)
        setSemanticMode(res.search_mode ?? 'image_similarity')
        setSemanticLatencyMs(typeof res.latency_ms === 'number' ? res.latency_ms : null)
        setSemanticVisualIndexed(
          typeof res.visual_indexed === 'number' ? res.visual_indexed : null,
        )
        setSemanticImageIndexed(
          typeof res.image_indexed === 'number' ? res.image_indexed : null,
        )
        setListError('')
        setCheckedIds(new Set())
        setResultMeta({ status: 'success', queryKey, reqSeq: seq })
      } catch (err) {
        if (seq !== reqSeqRef.current || ctrl.signal.aborted) return
        const msg = err instanceof Error ? err.message : '以图搜图失败'
        setItems([])
        setTotal(0)
        setSemanticMode(null)
        setSemanticLatencyMs(null)
        setSemanticVisualIndexed(null)
        setSemanticImageIndexed(null)
        setCheckedIds(new Set())
        setListError(msg)
        setResultMeta({ status: 'error', queryKey, reqSeq: seq })
        notice(msg, 'error')
      } finally {
        if (seq === reqSeqRef.current) setLoading(false)
      }
    },
    [streamFilter, triageFilter, statusFilter, notice, abortListRequest],
  )

  useEffect(
    () => () => {
      abortListRequest()
      statsAbortRef.current?.abort()
      reindexAbortRef.current?.abort()
    },
    [abortListRequest],
  )

  const loadCurrentList = useCallback(() => {
    if (imageSearch) {
      return loadImageSearchList(imageSearch, semanticQuery)
    }
    if (semanticActive && semanticQuery) {
      return loadSemanticList(semanticQuery)
    }
    return loadStandardList()
  }, [imageSearch, semanticActive, semanticQuery, loadImageSearchList, loadSemanticList, loadStandardList])

  const latestLoadCurrentListRef = useRef(loadCurrentList)
  latestLoadCurrentListRef.current = loadCurrentList

  // Fetch stats independently on mount
  useEffect(() => {
    void refreshStatsOnly()
  }, [refreshStatsOnly])

  // Fetch alert list independently whenever query/filters/page change
  useEffect(() => {
    void loadCurrentList()
  }, [loadCurrentList])

  // Clear batch selection whenever page, filters, or semantic query changes
  useEffect(() => {
    setCheckedIds(new Set())
  }, [currentQueryKey])

  // Deep link support (#alerts/<alertId>) from DataFlywheel
  useEffect(() => {
    if (deepLinkHandledRef.current || !listReady) return
    const targetId = readDeepLinkAlertId()
    if (!targetId) {
      deepLinkHandledRef.current = true
      return
    }
    const found = items.find((it) => it.id === targetId)
    if (found) {
      deepLinkHandledRef.current = true
      openDetail(found)
      return
    }
    const startDrawerSession = drawerSessionRef.current
    deepLinkHandledRef.current = true
    listAlerts({ q: targetId, page: 1, page_size: 20 })
      .then((res) => {
        if (drawerSessionRef.current !== startDrawerSession) return
        const exact = res.items.find((it) => it.id === targetId) ?? res.items[0]
        if (exact) openDetail(exact)
      })
      .catch(() => {
        // Ignore deep-link lookup failure silently
      })
  }, [items, listReady, openDetail])

  const handleSearchSubmit = (e?: React.FormEvent) => {
    e?.preventDefault()
    const q = searchInput.trim()
    if (imageSearch) {
      setCheckedIds(new Set())
      if (semanticQuery === q) {
        void loadImageSearchList(imageSearch, q)
      } else {
        setSemanticQuery(q)
      }
      return
    }
    if (!q) {
      setSemanticActive(false)
      setSemanticQuery('')
      setPage(1)
      return
    }
    setCheckedIds(new Set())
    if (semanticActive && semanticQuery === q) {
      void loadSemanticList(q)
    } else {
      setSemanticQuery(q)
      setSemanticActive(true)
    }
  }

  const handleFindSimilar = useCallback(
    (alert: AlertRecord) => {
      const label = `${alert.stream_name || alert.pipeline_id} (${alert.id.slice(0, 8)})`
      const previewUrl = alert.evidence?.full || alert.evidence?.annotated || undefined
      const next: ImageSearchState = {
        kind: 'alert',
        alertId: alert.id,
        label,
        previewUrl,
      }
      setCheckedIds(new Set())
      setSemanticActive(false)
      setSemanticQuery('')
      setSearchInput('')
      if (imageSearch?.kind === 'alert' && imageSearch.alertId === alert.id) {
        void loadImageSearchList(next, '')
      } else {
        setImageSearch(next)
      }
    },
    [imageSearch, loadImageSearchList],
  )

  const handleImageFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    const mime = (file.type || '').toLowerCase()
    const allowedMimes = new Set(['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/bmp'])
    const allowedExt = /\.(jpe?g|png|webp|bmp)$/i.test(file.name || '')
    if (mime ? !allowedMimes.has(mime) : !allowedExt) {
      notice('请选择 JPEG、PNG、WebP 或 BMP 图片文件', 'error')
      return
    }
    if (file.size > MAX_UPLOAD_IMAGE_BYTES) {
      notice('上传图片不能超过 8 MiB', 'error')
      return
    }
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : ''
      if (!dataUrl) {
        notice('读取图片失败，请重试', 'error')
        return
      }
      setCheckedIds(new Set())
      setSemanticActive(false)
      setSemanticQuery(searchInput.trim())
      setImageSearch({ kind: 'upload', name: file.name, dataUrl })
    }
    reader.onerror = () => {
      notice('读取图片失败，请重试', 'error')
    }
    reader.readAsDataURL(file)
  }

  const clearSearch = () => {
    setSearchInput('')
    setSemanticQuery('')
    setSemanticActive(false)
    setImageSearch(null)
    setSemanticMode(null)
    setSemanticLatencyMs(null)
    setSemanticVisualIndexed(null)
    setSemanticImageIndexed(null)
    setCheckedIds(new Set())
    setPage(1)
  }

  const handleReindexVisuals = useCallback(async () => {
    if (reindexing) return
    reindexAbortRef.current?.abort()
    const ctrl = new AbortController()
    reindexAbortRef.current = ctrl
    setReindexing(true)
    try {
      const res = await reindexAlertVisuals({ force: true, limit: 500 }, ctrl.signal)
      if (ctrl.signal.aborted) return
      const parts = [`更新 ${res.updated} 条`]
      if (res.skipped > 0) parts.push(`跳过 ${res.skipped} 条`)
      if (res.failed > 0) parts.push(`失败 ${res.failed} 条`)
      const vlmTail =
        typeof res.vlm_queued === 'number' && res.vlm_queued > 0
          ? `，后台 VLM 语义标注已入队 ${res.vlm_queued} 条`
          : ''
      notice(
        `视觉索引补建完成：${parts.join('，')}${vlmTail}`,
        res.failed > 0 && res.updated === 0 ? 'error' : 'success',
      )
      await latestLoadCurrentListRef.current()
    } catch (err) {
      if (ctrl.signal.aborted) return
      notice(err instanceof Error ? err.message : '补建视觉索引失败', 'error')
    } finally {
      if (reindexAbortRef.current === ctrl) {
        reindexAbortRef.current = null
        setReindexing(false)
      }
    }
  }, [reindexing, notice])

  const handleRefresh = () => {
    void loadCurrentList()
    void refreshStatsOnly()
  }

  const retryListOnly = () => {
    void loadCurrentList()
  }

  const resetAllFilters = () => {
    setStatusFilter('')
    setTriageFilter('')
    setStreamFilter('')
    setPage(1)
  }

  const selectedIndex = useMemo(
    () => (selected ? items.findIndex((it) => it.id === selected.id) : -1),
    [selected, items],
  )

  const goPrevAlert = useCallback(() => {
    if (selectedIndex > 0) {
      openDetail(items[selectedIndex - 1])
    }
  }, [selectedIndex, items, openDetail])

  const goNextAlert = useCallback(() => {
    if (selectedIndex >= 0 && selectedIndex < items.length - 1) {
      openDetail(items[selectedIndex + 1])
    }
  }, [selectedIndex, items, openDetail])

  const handleTriage = useCallback(
    async (
      alert: AlertRecord,
      verdict: 'confirmed' | 'false_positive' | 'ignored',
      extra?: {
        corrected_label?: string
        note?: string
        add_to_negative_memory?: boolean
        fromDrawer?: boolean
      },
    ) => {
      if (submittingIds.has(alert.id)) return
      const snapSeq = reqSeqRef.current
      const snapKey = currentQueryKey
      const snapDrawerSession = drawerSessionRef.current
      const willRemoveFromList = Boolean(statusFilter) && statusFilter !== verdict

      setSubmittingIds((prev) => {
        const next = new Set(prev)
        next.add(alert.id)
        return next
      })
      setSubmittingAction((prev) => ({ ...prev, [alert.id]: verdict }))

      try {
        const updated = await triageAlert(alert.id, {
          verdict,
          corrected_label: extra?.corrected_label?.trim() || undefined,
          note: extra?.note?.trim() || undefined,
          add_to_negative_memory: extra?.add_to_negative_memory ?? true,
        })

        const mergedUpdated: AlertRecord = {
          ...updated,
          ...(typeof alert.search_score === 'number' ? { search_score: alert.search_score } : {}),
          ...(alert.search_reason ? { search_reason: alert.search_reason } : {}),
          ...(alert.matched_snippet ? { matched_snippet: alert.matched_snippet } : {}),
          ...(!updated.visual_index && alert.visual_index
            ? { visual_index: alert.visual_index }
            : {}),
        }

        const sameListGen =
          reqSeqRef.current === snapSeq && latestQueryKeyRef.current === snapKey
        const sameDrawerTarget =
          drawerSessionRef.current === snapDrawerSession &&
          selectedIdRef.current === alert.id

        let nextCandidate: AlertRecord | null = null
        if (sameListGen) {
          const liveItems = latestItemsRef.current
          const curIdx = liveItems.findIndex((it) => it.id === alert.id)
          nextCandidate =
            curIdx >= 0
              ? willRemoveFromList
                ? liveItems[curIdx + 1] ?? liveItems[curIdx - 1] ?? null
                : liveItems[curIdx + 1] ?? null
              : null

          if (willRemoveFromList) {
            setItems((prev) => prev.filter((it) => it.id !== mergedUpdated.id))
            setTotal((t) => Math.max(0, t - 1))
            setCheckedIds((prev) => {
              if (!prev.has(mergedUpdated.id)) return prev
              const next = new Set(prev)
              next.delete(mergedUpdated.id)
              return next
            })
          } else {
            setItems((prev) => prev.map((it) => (it.id === mergedUpdated.id ? mergedUpdated : it)))
          }
        }

        if (sameListGen && sameDrawerTarget) {
          if (extra?.fromDrawer && autoAdvance) {
            if (nextCandidate) {
              openDetail(nextCandidate)
            } else if (willRemoveFromList) {
              closeDetail()
            } else {
              setSelected((cur) => (cur?.id === mergedUpdated.id ? mergedUpdated : cur))
            }
          } else {
            setSelected((cur) => (cur?.id === mergedUpdated.id ? mergedUpdated : cur))
          }
        }

        void refreshStatsOnly()

        const baseMsg =
          verdict === 'false_positive'
            ? '已标记为误报，样本已沉淀至数据飞轮并更新防误报记忆'
            : verdict === 'confirmed'
              ? '已确认真警，样本已归档至数据飞轮'
              : '已忽略该条告警'
        const tailMsg =
          sameListGen &&
          sameDrawerTarget &&
          extra?.fromDrawer &&
          autoAdvance &&
          !nextCandidate &&
          willRemoveFromList
            ? '（本页当前筛选告警已全部复核完成）'
            : ''
        notice(`${baseMsg}${tailMsg}`, 'success')
      } catch (err) {
        notice(err instanceof Error ? err.message : '处置失败', 'error')
      } finally {
        setSubmittingIds((prev) => {
          const next = new Set(prev)
          next.delete(alert.id)
          return next
        })
        setSubmittingAction((prev) => {
          const next = { ...prev }
          delete next[alert.id]
          return next
        })
      }
    },
    [
      submittingIds,
      currentQueryKey,
      statusFilter,
      autoAdvance,
      openDetail,
      closeDetail,
      refreshStatsOnly,
      notice,
    ],
  )

  const validCheckedIds = useMemo(() => {
    if (!listReady) return [] as string[]
    const visibleIds = new Set(items.map((it) => it.id))
    return Array.from(checkedIds).filter((id) => visibleIds.has(id))
  }, [listReady, items, checkedIds])

  const handleBatch = async (verdict: 'confirmed' | 'false_positive' | 'ignored') => {
    if (!listReady || batchBusy) return
    const snapSeq = reqSeqRef.current
    const snapKey = currentQueryKey
    const ids = validCheckedIds
    if (!ids.length) return

    const verdictText =
      verdict === 'confirmed'
        ? '确认真警'
        : verdict === 'false_positive'
          ? '标为误报'
          : '忽略'

    if (ids.length >= 3) {
      const ok = await confirm({
        title: `批量${verdictText}`,
        message: `确定要将已勾选的 ${ids.length} 条告警批量${verdictText}吗？`,
        impacts:
          verdict === 'false_positive'
            ? [
                `共 ${ids.length} 条告警状态将更新为「人工标为误报」`,
                '对应抓拍证据将作为负样本沉淀至数据飞轮',
              ]
            : verdict === 'confirmed'
              ? [
                  `共 ${ids.length} 条告警状态将更新为「人工确认真警」`,
                  '对应抓拍证据将作为正样本归档至数据飞轮',
                ]
              : [`共 ${ids.length} 条告警将标记为「已忽略」`],
        confirmText: `确认批量${verdictText}`,
        tone: verdict === 'confirmed' ? 'warning' : 'primary',
      })
      if (!ok) return
    }

    // Re-verify list generation and visible items before dispatching batch mutation
    if (reqSeqRef.current !== snapSeq || latestQueryKeyRef.current !== snapKey) {
      notice('列表条件已变更，已取消本次批量提交', 'info')
      return
    }
    const currentIdSet = new Set(latestItemsRef.current.map((it) => it.id))
    const verifiedIds = ids.filter((id) => currentIdSet.has(id))
    if (!verifiedIds.length) {
      setCheckedIds(new Set())
      return
    }

    setBatchBusy(true)
    try {
      const res = await batchTriageAlerts({ ids: verifiedIds, verdict })
      notice(`已批量${verdictText} ${res.updated} 条告警`, 'success')
      void refreshStatsOnly()
      const sameListGen =
        reqSeqRef.current === snapSeq && latestQueryKeyRef.current === snapKey
      if (sameListGen) {
        setCheckedIds(new Set())
        await latestLoadCurrentListRef.current()
      }
    } catch (err) {
      notice(err instanceof Error ? err.message : '批量处置失败', 'error')
    } finally {
      setBatchBusy(false)
    }
  }

  // Keyboard shortcuts while detail drawer is open
  // 1=confirm, 2=false_positive, 3=ignore, ArrowLeft/k=prev, ArrowRight/j=next
  useEffect(() => {
    if (!selected || lightbox) return
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return
      const el = e.target as HTMLElement | null
      const tag = el?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el?.isContentEditable) {
        return
      }
      if (e.key === 'ArrowLeft' || e.key === 'k' || e.key === 'K') {
        e.preventDefault()
        goPrevAlert()
        return
      }
      if (e.key === 'ArrowRight' || e.key === 'j' || e.key === 'J') {
        e.preventDefault()
        goNextAlert()
        return
      }
      if (submittingIds.has(selected.id)) return
      if (e.key === '1') {
        e.preventDefault()
        void handleTriage(selected, 'confirmed', {
          corrected_label: correctedLabel,
          note,
          fromDrawer: true,
        })
      } else if (e.key === '2') {
        e.preventDefault()
        void handleTriage(selected, 'false_positive', {
          corrected_label: correctedLabel,
          note,
          add_to_negative_memory: addMemory,
          fromDrawer: true,
        })
      } else if (e.key === '3') {
        e.preventDefault()
        void handleTriage(selected, 'ignored', {
          note,
          fromDrawer: true,
        })
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [
    selected,
    lightbox,
    correctedLabel,
    note,
    addMemory,
    submittingIds,
    handleTriage,
    goPrevAlert,
    goNextAlert,
  ])

  const toggleCheck = (id: string) => {
    if (!listReady) return
    if (!items.some((it) => it.id === id)) return
    setCheckedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const allPageChecked =
    listReady && items.length > 0 && validCheckedIds.length === items.length
  const toggleSelectAllPage = () => {
    if (!listReady || items.length === 0) return
    if (allPageChecked) {
      setCheckedIds(new Set())
    } else {
      setCheckedIds(new Set(items.map((it) => it.id)))
    }
  }

  const primaryThumb = (a: AlertRecord) =>
    a.evidence?.annotated || a.evidence?.full || a.evidence?.strip || a.evidence?.crops?.[0]

  // Enrich detections for interactive DetectionOverlay inside drawer
  const drawerFrameW = selected?.small_model.frame_width || naturalSize?.width || 0
  const drawerFrameH = selected?.small_model.frame_height || naturalSize?.height || 0
  const enrichedDrawerDets = useMemo(() => {
    if (!selected) return []
    const rawDets = selected.small_model.detections ?? []
    if (!rawDets.length) return []
    return enrichDetections(rawDets, drawerFrameW || 1280, drawerFrameH || 720)
  }, [selected, drawerFrameW, drawerFrameH])

  const hasBoxCoords = useMemo(
    () => enrichedDrawerDets.some((d) => Array.isArray(d.box) && d.box.length >= 4),
    [enrichedDrawerDets],
  )

  const overlayOptions = useMemo(
    () => ({
      ...DEFAULT_OVERLAY_OPTIONS,
      showBoxes:
        evidenceTab === 'full'
          ? showOverlayBoxes
          : evidenceTab === 'annotated' && Boolean(hoveredDetKey),
      showSizeArea: false,
      showCoords: false,
    }),
    [evidenceTab, showOverlayBoxes, hoveredDetKey],
  )

  const overlayDetections = useMemo(() => {
    if (evidenceTab === 'annotated' && hoveredDetKey) {
      return enrichedDrawerDets.filter((d) => d.boxKey === hoveredDetKey)
    }
    return enrichedDrawerDets
  }, [evidenceTab, hoveredDetKey, enrichedDrawerDets])

  const openMainLightbox = async () => {
    if (!selected) return
    const titleBase = `${selected.stream_name || selected.pipeline_id} · ${time(selected.created)}`
    try {
      if (evidenceTab === 'strip' && selected.evidence?.strip) {
        const url = await fetchEvidenceUrl(selected.evidence.strip)
        setLightbox({ src: url, alt: '时序 3 帧', title: `${titleBase}（时序 3 帧）` })
        return
      }
      const fullPath = selected.evidence?.full
      const annPath = selected.evidence?.annotated
      if (fullPath && annPath) {
        const [fullUrl, annUrl] = await Promise.all([
          fetchEvidenceUrl(fullPath),
          fetchEvidenceUrl(annPath),
        ])
        if (evidenceTab === 'annotated' || showOverlayBoxes) {
          setLightbox({
            src: fullUrl,
            altSrc: annUrl,
            origLabel: '全景原图',
            altLabel: '标注框图',
            alt: '告警证据图',
            title: titleBase,
          })
        } else {
          setLightbox({
            src: annUrl,
            altSrc: fullUrl,
            origLabel: '标注框图',
            altLabel: '全景原图',
            alt: '告警证据图',
            title: titleBase,
          })
        }
        return
      }
      const singlePath =
        evidenceTab === 'annotated' ? annPath || fullPath : fullPath || annPath
      if (singlePath) {
        const url = await fetchEvidenceUrl(singlePath)
        setLightbox({ src: url, alt: '告警证据图', title: titleBase })
      }
    } catch {
      notice('证据大图加载失败', 'error')
    }
  }

  const openCropLightbox = async (cropPath: string, idx: number) => {
    if (!selected) return
    try {
      const url = await fetchEvidenceUrl(cropPath)
      setLightbox({
        src: url,
        alt: `目标特写 ${idx + 1}`,
        title: `${selected.stream_name || selected.pipeline_id} · 目标特写 #${idx + 1}`,
      })
    } catch {
      notice('特写图加载失败', 'error')
    }
  }

  const handleToggleOverlayBoxes = () => {
    if (!selected) return
    if (evidenceTab === 'annotated') {
      if (selected.evidence?.full) {
        setEvidenceTab('full')
        setShowOverlayBoxes(false)
      }
      return
    }
    if (evidenceTab === 'full') {
      if (hasBoxCoords) {
        setShowOverlayBoxes((v) => !v)
      } else if (selected.evidence?.annotated) {
        setEvidenceTab('annotated')
        setShowOverlayBoxes(true)
      }
    }
  }

  const isHighRiskPending = statusFilter === 'pending' && triageFilter === 'confirmed'
  const hasAnyFilter = Boolean(statusFilter || triageFilter || streamFilter)
  const selectedSubmitting = selected ? submittingIds.has(selected.id) : false
  const selectedDetections = selected?.small_model.detections ?? []
  const visibleDetections = showAllDets ? selectedDetections : selectedDetections.slice(0, 5)

  const hasFreshStats = Boolean(stats) && !statsError
  const headerStatus =
    statsLoading && !stats ? (
      <StatusDot tone="neutral" label="统计加载中…" />
    ) : statsError && !stats ? (
      <StatusDot tone="danger" label="统计加载失败" title={statsError} />
    ) : statsError && stats ? (
      <StatusDot
        tone="warning"
        label={`统计可能过期（上次 ${stats.pending} 待处置）`}
        title={statsError}
      />
    ) : hasFreshStats && stats ? (
      stats.pending > 0 ? (
        <StatusDot tone="warning" pulse label={`${stats.pending} 条待处置`} />
      ) : (
        <StatusDot tone="success" label="全部已处置" />
      )
    ) : (
      <StatusDot tone="neutral" label="统计待同步" />
    )

  const kpiItems = [
    {
      key: 'all',
      label: '小模型初筛总量',
      value: stats ? stats.screened.toLocaleString() : '—',
      sub: stats
        ? `高置信直出 ${stats.direct_confirmed} · 规则过滤 ${stats.rule_filtered}${statsError ? '（可能过期）' : ''}`
        : statsError
          ? '统计加载失败'
          : '加载中…',
      active: !statusFilter && !triageFilter,
      title: '点击查看全部告警',
      onClick: () => {
        setStatusFilter('')
        setTriageFilter('')
        setPage(1)
      },
    },
    {
      key: 'vlm_confirmed',
      label: 'VLM 大模型复核',
      value: stats ? stats.vlm_reviewed.toLocaleString() : '—',
      sub: stats
        ? `均耗 ${stats.avg_vlm_latency_ms} ms · ${stats.vlm_tokens_total.toLocaleString()} tokens`
        : statsError
          ? '统计加载失败'
          : '加载中…',
      active: triageFilter === 'confirmed' && !statusFilter,
      title: '点击筛选 VLM 确认真警',
      onClick: () => {
        setStatusFilter('')
        setTriageFilter('confirmed')
        setPage(1)
      },
    },
    {
      key: 'vlm_filtered',
      label: 'VLM 拦截误报',
      value: stats ? stats.vlm_filtered : '—',
      unit: stats ? `${stats.false_positive_reduction_rate}% 降误报` : undefined,
      tone: (stats ? 'success' : 'neutral') as 'success' | 'neutral',
      sub: stats
        ? `困难样本 ${stats.feedback_samples} · 防误报规则 ${stats.negative_memories}`
        : statsError
          ? '统计加载失败'
          : '加载中…',
      active: triageFilter === 'filtered' && !statusFilter,
      title: '点击筛选 VLM 过滤拦截记录',
      onClick: () => {
        setStatusFilter('')
        setTriageFilter('filtered')
        setPage(1)
      },
    },
    {
      key: 'pending',
      label: '待人工处置',
      value: stats ? String(stats.pending) : '—',
      tone: (stats && stats.pending > 0 ? 'warning' : 'neutral') as 'warning' | 'neutral',
      sub: stats
        ? `人工确认 ${stats.human_confirmed} · 人工误报 ${stats.human_false_positive}`
        : statsError
          ? '统计加载失败'
          : '加载中…',
      active: statusFilter === 'pending' && !triageFilter,
      title: '点击筛选待人工处置告警',
      onClick: () => {
        setStatusFilter('pending')
        setTriageFilter('')
        setPage(1)
      },
    },
  ]

  return (
    <div className="stack">
      <PageHeader
        title="告警复核"
        description="支持自然语言以文搜告警、证据框联动核查与一键反哺数据飞轮"
        status={headerStatus}
        secondaryActions={
          <>
            <button
              type="button"
              className="ghost btn-sm"
              onClick={handleRefresh}
              disabled={loading}
            >
              <RefreshCw size={14} className={loading ? 'animate-spin' : undefined} />
              刷新
            </button>
            <button type="button" className="btn-sm" onClick={() => navigate('#flywheel')}>
              <Layers size={14} />
              数据飞轮{stats ? ` (${stats.feedback_samples})` : ''}
            </button>
          </>
        }
        primaryAction={
          <button
            type="button"
            className={isHighRiskPending ? 'accent-btn btn-sm' : 'primary btn-sm'}
            title="一键组合筛选：VLM 确认真警 + 待人工处置"
            onClick={() => {
              if (isHighRiskPending) {
                setStatusFilter('')
                setTriageFilter('')
              } else {
                setStatusFilter('pending')
                setTriageFilter('confirmed')
              }
              setPage(1)
            }}
          >
            <ShieldAlert size={14} />
            {isHighRiskPending ? '退出高危筛选' : '高危待复核'}
          </button>
        }
      />

      {/* Flat Hairline-Divided Interactive Metric Strip */}
      <MetricStrip items={kpiItems} ariaLabel="告警统计与快捷筛选" />

      {statsError && (
        <div className="inline-alert" role="alert">
          <AlertCircle size={15} />
          <span className="grow">
            告警统计获取失败（{statsError}），告警列表仍可正常查看与处置。
          </span>
          <button
            type="button"
            className="btn-sm"
            disabled={statsLoading}
            onClick={() => void refreshStatsOnly()}
          >
            <RefreshCw size={13} className={statsLoading ? 'animate-spin' : undefined} />
            重试统计
          </button>
        </div>
      )}

      {listError && (
        <div className="inline-alert" role="alert">
          <AlertCircle size={15} />
          <span className="grow">告警列表加载失败：{listError}</span>
          <button
            type="button"
            className="btn-sm"
            disabled={loading}
            onClick={retryListOnly}
          >
            <RefreshCw size={13} className={loading ? 'animate-spin' : undefined} />
            重试列表
          </button>
        </div>
      )}

      {/* Single-Row Calm Filter Bar */}
      <div ref={listTopRef} className="stack-sm scroll-anchor">
        <FilterBar
          left={
            <form
              onSubmit={handleSearchSubmit}
              className="row"
              style={{ gap: 8, flex: '1 1 320px', flexWrap: 'nowrap' }}
            >
              <div style={{ position: 'relative', flex: 1, minWidth: 180 }}>
                <Search
                  size={14}
                  style={{
                    position: 'absolute',
                    left: 10,
                    top: '50%',
                    transform: 'translateY(-50%)',
                    color: 'var(--muted)',
                    pointerEvents: 'none',
                  }}
                />
                <input
                  type="text"
                  value={searchInput}
                  onChange={(e) => {
                    const val = e.target.value
                    setSearchInput(val)
                    if (!val.trim() && semanticActive) {
                      setSemanticActive(false)
                      setSemanticQuery('')
                      setSemanticMode(null)
                      setSemanticLatencyMs(null)
                      setSemanticVisualIndexed(null)
                      setPage(1)
                    }
                  }}
                  placeholder="以文搜图：如 白色衣服、手持手机、未戴安全帽…"
                  style={{ width: '100%', paddingLeft: 32, paddingRight: searchInput ? 28 : 10 }}
                />
                {searchInput && (
                  <button
                    type="button"
                    className="icon-btn btn-sm"
                    aria-label="清空搜索词"
                    title="清空搜索词"
                    onClick={clearSearch}
                    style={{
                      position: 'absolute',
                      right: 3,
                      top: '50%',
                      transform: 'translateY(-50%)',
                    }}
                  >
                    <X size={13} />
                  </button>
                )}
              </div>
              <button type="submit" className="btn-sm" disabled={searching}>
                {searching ? <LoaderCircle size={13} className="animate-spin" /> : <Sparkles size={13} />}
                {searching ? '检索中' : '语义搜索'}
              </button>
              <input
                ref={imageFileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,image/bmp"
                aria-label="上传图片进行以图搜图"
                style={{ display: 'none' }}
                onChange={handleImageFileChange}
              />
              <button
                type="button"
                className="btn-sm"
                disabled={searching}
                title="上传图片搜索相似告警（支持 JPEG/PNG/WebP/BMP，≤8 MiB）"
                onClick={() => imageFileInputRef.current?.click()}
              >
                <ImagePlus size={13} />
                以图搜图
              </button>
            </form>
          }
          right={
            <>
              <select
                aria-label="按处置状态筛选"
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value)
                  setPage(1)
                }}
              >
                {STATUS_FILTERS.map((f) => (
                  <option key={`st-${f.value || 'all'}`} value={f.value}>
                    状态：{f.label}
                  </option>
                ))}
              </select>

              <select
                aria-label="按 AI 结论筛选"
                value={triageFilter}
                onChange={(e) => {
                  setTriageFilter(e.target.value)
                  setPage(1)
                }}
              >
                {TRIAGE_FILTERS.map((f) => (
                  <option key={`tr-${f.value || 'all'}`} value={f.value}>
                    结论：{f.label}
                  </option>
                ))}
              </select>

              <select
                aria-label="按视频流点位筛选"
                value={streamFilter}
                onChange={(e) => {
                  setStreamFilter(e.target.value)
                  setPage(1)
                }}
                style={{ maxWidth: 170 }}
              >
                <option value="">全部点位</option>
                {data.streams.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
              </select>

              {hasAnyFilter && (
                <button type="button" className="ghost btn-sm" onClick={resetAllFilters}>
                  <RotateCcw size={12} /> 重置
                </button>
              )}

              {listReady && items.length > 0 && (
                <label
                  className="row"
                  style={{
                    gap: 6,
                    fontSize: 12,
                    cursor: 'pointer',
                    padding: '4px 9px',
                    borderRadius: 7,
                    border: '1px solid var(--sep)',
                    background: allPageChecked ? 'var(--accent-soft)' : 'var(--surface-2)',
                  }}
                >
                  <input
                    type="checkbox"
                    checked={allPageChecked}
                    disabled={!listReady}
                    onChange={toggleSelectAllPage}
                  />
                  <span>全选 ({items.length})</span>
                </label>
              )}
            </>
          }
        />

        {/* Semantic / Image Search Active Hit Banner */}
        {isSearchActive && (
          <div className="feed-buffer-bar">
            <div className="row" style={{ gap: 8, fontSize: 12.5, flexWrap: 'wrap' }}>
              {imageSearch?.kind === 'upload' ? (
                <img
                  src={imageSearch.dataUrl}
                  alt="上传检索图"
                  style={{ width: 24, height: 24, objectFit: 'cover', borderRadius: 4, flexShrink: 0 }}
                />
              ) : (
                <Sparkles size={14} />
              )}
              <span>
                {imageSearch ? (
                  loading ? (
                    <>
                      正在以图搜图「<strong>{imageSearch.kind === 'upload' ? imageSearch.name : imageSearch.label}</strong>」…
                    </>
                  ) : listError ? (
                    <>
                      以图搜图「<strong>{imageSearch.kind === 'upload' ? imageSearch.name : imageSearch.label}</strong>」检索失败
                    </>
                  ) : listReady ? (
                    <>
                      以图搜图「<strong>{imageSearch.kind === 'upload' ? imageSearch.name : imageSearch.label}</strong>」
                      {semanticQuery ? ` + 「${semanticQuery}」` : ''}命中 <strong>{total}</strong> 条
                      {imageSearch.kind === 'alert' ? '（已排除自身）' : ''}
                      {hasAnyFilter ? '（已叠加筛选）' : ''}
                    </>
                  ) : (
                    <>
                      以图搜图「<strong>{imageSearch.kind === 'upload' ? imageSearch.name : imageSearch.label}</strong>」
                    </>
                  )
                ) : loading ? (
                  <>正在以文搜图「<strong>{semanticQuery}</strong>」…</>
                ) : listError ? (
                  <>以文搜图「<strong>{semanticQuery}</strong>」检索失败</>
                ) : listReady ? (
                  <>
                    以文搜图「<strong>{semanticQuery}</strong>」命中 <strong>{total}</strong> 条
                    {hasAnyFilter ? '（已叠加筛选）' : ''}
                  </>
                ) : (
                  <>以文搜图「<strong>{semanticQuery}</strong>」</>
                )}
              </span>
              {listReady && semanticLatencyMs != null && (
                <span className="muted mono" style={{ fontSize: 11.5 }}>
                  {formatLatencyMs(semanticLatencyMs)}
                </span>
              )}
              {listReady && semanticMode && (
                <Badge tone={(SEARCH_MODE_META[semanticMode] ?? { tone: 'neutral' as const }).tone}>
                  {(SEARCH_MODE_META[semanticMode] ?? { label: semanticMode }).label}
                </Badge>
              )}
              {listReady && semanticVisualIndexed != null && (
                <span className="muted" style={{ fontSize: 11.5 }}>
                  视觉索引 {semanticVisualIndexed} 条
                  {imageSearch && semanticImageIndexed != null
                    ? ` · 图像特征 ${semanticImageIndexed} 条`
                    : ''}
                </span>
              )}
            </div>
            <div className="row" style={{ gap: 6, flexShrink: 0, flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn-sm"
                disabled={reindexing}
                title="为缺少视觉特征的历史告警补建索引，提升以文搜图召回率"
                onClick={() => void handleReindexVisuals()}
              >
                {reindexing ? (
                  <LoaderCircle size={13} className="animate-spin" />
                ) : (
                  <Sparkles size={13} />
                )}
                {reindexing ? '补建中…' : '补建视觉索引'}
              </button>
              <button type="button" className="ghost btn-sm" onClick={clearSearch}>
                <X size={13} /> 退出检索
              </button>
            </div>
          </div>
        )}

        {/* Batch Triage Bar */}
        {listReady && validCheckedIds.length > 0 && (
          <div className="feed-buffer-bar">
            <span style={{ fontSize: 12.5, fontWeight: 500 }}>
              已勾选 <strong>{validCheckedIds.length}</strong> 条告警
              {validCheckedIds.length >= 3 ? '（批量提交前将弹窗确认）' : ''}
            </span>
            <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn-sm"
                disabled={batchBusy}
                onClick={() => void handleBatch('confirmed')}
              >
                {batchBusy ? <LoaderCircle size={13} className="animate-spin" /> : <CheckCircle2 size={13} />}
                批量真警
              </button>
              <button
                type="button"
                className="btn-sm"
                disabled={batchBusy}
                onClick={() => void handleBatch('false_positive')}
              >
                {batchBusy ? <LoaderCircle size={13} className="animate-spin" /> : <ShieldCheck size={13} />}
                批量误报
              </button>
              <button
                type="button"
                className="ghost btn-sm"
                disabled={batchBusy}
                onClick={() => void handleBatch('ignored')}
              >
                批量忽略
              </button>
              <button
                type="button"
                className="ghost btn-sm"
                disabled={batchBusy}
                onClick={() => setCheckedIds(new Set())}
              >
                取消
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Alert Cards Grid */}
      {loading ? (
        <div className="alert-grid">
          {Array.from({ length: 6 }).map((_, idx) => (
            <div key={idx} className="alert-card">
              <div className="skeleton-box" style={{ height: 164, borderRadius: 0 }} />
              <div className="alert-card-body">
                <div className="skeleton-box" style={{ height: 16, width: '68%' }} />
                <div className="skeleton-box" style={{ height: 14, width: '90%' }} />
                <div className="skeleton-box" style={{ height: 30, width: '100%' }} />
              </div>
            </div>
          ))}
        </div>
      ) : listError ? (
        <section className="surface">
          <Empty
            title={isSearchActive ? (imageSearch ? '以图搜图失败' : '语义检索失败') : '告警列表加载失败'}
            description={listError}
            action={
              <div className="row" style={{ gap: 8, justifyContent: 'center' }}>
                <button type="button" className="primary btn-sm" onClick={retryListOnly}>
                  <RefreshCw size={13} /> 重试列表
                </button>
                {isSearchActive && (
                  <button type="button" className="btn-sm" onClick={clearSearch}>
                    退出检索
                  </button>
                )}
              </div>
            }
          />
        </section>
      ) : !listReady || items.length === 0 ? (
        <section className="surface">
          <Empty
            title={isSearchActive ? '未检索到匹配的告警事件' : '暂无符合条件的视觉告警'}
            description={
              isSearchActive
                ? imageSearch
                  ? '可尝试补建视觉索引、换一张图片或放宽筛选条件'
                  : '可尝试换用更简洁的场景描述，或放宽筛选条件'
                : hasAnyFilter
                  ? '当前筛选组合下没有告警记录，可重置筛选查看全部'
                  : '启动视频流分析任务后，触发的异常告警将汇集于此'
            }
            action={
              isSearchActive ? (
                <button type="button" className="primary btn-sm" onClick={clearSearch}>
                  退出检索
                </button>
              ) : hasAnyFilter ? (
                <button type="button" className="primary btn-sm" onClick={resetAllFilters}>
                  重置筛选条件
                </button>
              ) : (
                <button
                  type="button"
                  className="primary btn-sm"
                  onClick={() => navigate('#streams')}
                >
                  前往视频流
                </button>
              )
            }
          />
        </section>
      ) : (
        <>
          <div className="alert-grid">
            {items.map((a) => {
              const tMeta = TRIAGE_BADGE[a.triage_result] ?? TRIAGE_BADGE.screened
              const sMeta = STATUS_BADGE[a.status] ?? STATUS_BADGE.pending
              const checked = checkedIds.has(a.id)
              const busy = submittingIds.has(a.id)
              const busyKind = submittingAction[a.id]
              const isConfirmed = a.status === 'confirmed'
              const isFalsePos = a.status === 'false_positive'
              const labels = Array.from(
                new Set((a.small_model.detections ?? []).map((d) => localizeLabel(d.label))),
              ).slice(0, 3)
              const visualTags = pickCardVisualTags(a.visual_index?.tags, 3)

              return (
                <article
                  key={a.id}
                  className={`alert-card ${checked ? 'is-selected' : ''}`}
                >
                  <div className="alert-card-media" onClick={() => openDetail(a)}>
                    <EvidenceImg
                      src={primaryThumb(a)}
                      alt={a.stream_name || a.pipeline_id}
                      style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                    />
                    <label
                      onClick={(e) => e.stopPropagation()}
                      style={{
                        position: 'absolute',
                        top: 8,
                        left: 8,
                        background: 'rgba(15,23,42,0.72)',
                        borderRadius: 6,
                        padding: '3px 6px',
                        display: 'flex',
                        alignItems: 'center',
                      }}
                    >
                      <input
                        type="checkbox"
                        aria-label={`选择告警 ${a.stream_name || a.id}`}
                        checked={checked}
                        onChange={() => toggleCheck(a.id)}
                      />
                    </label>
                    <div
                      style={{
                        position: 'absolute',
                        top: 8,
                        right: 8,
                        display: 'flex',
                        gap: 4,
                      }}
                    >
                      <Badge tone={tMeta.tone}>{tMeta.label}</Badge>
                    </div>
                    {a.evidence?.strip && (
                      <span
                        style={{
                          position: 'absolute',
                          bottom: 8,
                          left: 8,
                          fontSize: 11,
                          padding: '2px 7px',
                          borderRadius: 6,
                          background: 'rgba(15,23,42,0.76)',
                          color: '#f8fafc',
                        }}
                      >
                        3 帧时序
                      </span>
                    )}
                    {typeof a.search_score === 'number' && (
                      <span
                        title={a.search_reason || undefined}
                        style={{
                          position: 'absolute',
                          bottom: 8,
                          right: 8,
                          fontSize: 11,
                          fontWeight: 600,
                          padding: '2px 7px',
                          borderRadius: 6,
                          background: 'rgba(59,91,253,0.9)',
                          color: '#fff',
                        }}
                      >
                        匹配 {Math.min(100, Math.max(0, Math.round(a.search_score * 100)))}%
                      </span>
                    )}
                  </div>

                  <div className="alert-card-body">
                    <div className="row-between" style={{ gap: 6 }}>
                      <strong
                        style={{
                          fontSize: 13.5,
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                        title={a.stream_name || a.pipeline_id}
                      >
                        {a.stream_name || a.pipeline_id}
                      </strong>
                      <span
                        className="muted"
                        style={{ fontSize: 11, whiteSpace: 'nowrap' }}
                        title={time(a.created)}
                      >
                        {relativeTime(a.created)}
                      </span>
                    </div>

                    <div className="row-between" style={{ gap: 6, flexWrap: 'wrap' }}>
                      <StatusDot tone={sMeta.tone} label={sMeta.label} />
                      <span className="muted" style={{ fontSize: 11.5 }}>
                        {(a.small_model.score * 100).toFixed(0)}%
                        {typeof a.fused_score === 'number'
                          ? ` · 融合 ${(a.fused_score * 100).toFixed(0)}%`
                          : ''}
                        {labels.length > 0 ? ` · ${labels.join('/')}` : ''}
                      </span>
                    </div>

                    <p className="alert-card-desc">
                      {a.vlm_review?.description || a.answer || a.visual_index?.caption || '小模型触发'}
                    </p>

                    {a.search_reason && (
                      <div className="alert-search-reason" title={a.search_reason}>
                        {a.search_reason}
                      </div>
                    )}

                    {visualTags.length > 0 && (
                      <div className="alert-visual-tags" aria-label="视觉标签">
                        {visualTags.map((tag) => (
                          <span key={tag} className="alert-visual-tag">
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}

                    <div className="alert-card-foot">
                      <div className="row" style={{ gap: 4, flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="ghost btn-sm"
                          disabled={busy}
                          title="确认真警并归档正样本"
                          style={
                            isConfirmed
                              ? {
                                  background: 'var(--danger-soft)',
                                  borderColor: 'rgba(239, 68, 68, 0.28)',
                                  color: 'var(--danger)',
                                  fontWeight: 600,
                                }
                              : undefined
                          }
                          onClick={() => void handleTriage(a, 'confirmed')}
                        >
                          {busy && busyKind === 'confirmed' ? (
                            <LoaderCircle size={13} className="animate-spin" />
                          ) : (
                            <ShieldAlert size={13} />
                          )}
                          {isConfirmed ? '已确认真警' : '真警'}
                        </button>
                        <button
                          type="button"
                          className="ghost btn-sm"
                          disabled={busy}
                          title="标为误报并加入防误报记忆"
                          style={
                            isFalsePos
                              ? {
                                  background: 'var(--ok-soft)',
                                  borderColor: 'rgba(16, 185, 129, 0.3)',
                                  color: 'var(--ok)',
                                  fontWeight: 600,
                                }
                              : undefined
                          }
                          onClick={() => void handleTriage(a, 'false_positive')}
                        >
                          {busy && busyKind === 'false_positive' ? (
                            <LoaderCircle size={13} className="animate-spin" />
                          ) : isFalsePos ? (
                            <CheckCircle2 size={13} />
                          ) : (
                            <XCircle size={13} />
                          )}
                          {isFalsePos ? '已标误报' : '误报'}
                        </button>
                      </div>
                      <div className="row" style={{ gap: 4 }}>
                        <button
                          type="button"
                          className="ghost btn-sm"
                          title="以当前告警画面搜索相似告警"
                          onClick={() => handleFindSimilar(a)}
                        >
                          <ImagePlus size={13} /> 找相似
                        </button>
                        <button
                          type="button"
                          className="ghost btn-sm"
                          onClick={() => openDetail(a)}
                        >
                          <Eye size={13} /> 核查
                        </button>
                      </div>
                    </div>
                  </div>
                </article>
              )
            })}
          </div>

          {!isSearchActive && (
            <Pagination
              total={total}
              page={page}
              pageSize={pageSize}
              label="告警记录"
              scrollTargetRef={listTopRef}
              onPageChange={setPage}
              onPageSizeChange={(sz) => {
                setPageSize(sz)
                setPage(1)
              }}
            />
          )}
        </>
      )}

      {/* Detail Triage Pipeline Drawer */}
      {selected && (
        <Drawer
          title={`告警复核 · ${selected.stream_name || selected.pipeline_id}`}
          subtitle={`告警 ID：${selected.id} · ${time(selected.created)}`}
          width={760}
          close={closeDetail}
          headerExtra={
            <div className="row" style={{ gap: 4, flexShrink: 0 }}>
              <button
                type="button"
                className="btn-sm"
                disabled={selectedIndex <= 0}
                title="上一条 (← / K)"
                onClick={goPrevAlert}
              >
                <ChevronLeft size={14} />
                上一条
              </button>
              <span
                className="mono"
                style={{
                  fontSize: 12,
                  color: 'var(--muted)',
                  padding: '0 6px',
                  minWidth: 48,
                  textAlign: 'center',
                }}
              >
                {selectedIndex >= 0 ? `${selectedIndex + 1} / ${items.length}` : '—'}
              </span>
              <button
                type="button"
                className="btn-sm"
                disabled={selectedIndex < 0 || selectedIndex >= items.length - 1}
                title="下一条 (→ / J)"
                onClick={goNextAlert}
              >
                下一条
                <ChevronRight size={14} />
              </button>
            </div>
          }
        >
          <div className="stack" style={{ gap: 14 }}>
            <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
              <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                <Badge tone={(TRIAGE_BADGE[selected.triage_result] ?? TRIAGE_BADGE.screened).tone}>
                  {(TRIAGE_BADGE[selected.triage_result] ?? TRIAGE_BADGE.screened).label}
                </Badge>
                <Badge tone={(STATUS_BADGE[selected.status] ?? STATUS_BADGE.pending).tone}>
                  {(STATUS_BADGE[selected.status] ?? STATUS_BADGE.pending).label}
                </Badge>
                {typeof selected.search_score === 'number' && (
                  <Badge tone="indigo">
                    语义匹配 {Math.min(100, Math.max(0, Math.round(selected.search_score * 100)))}%
                    {selected.search_reason ? ` · ${selected.search_reason}` : ''}
                  </Badge>
                )}
              </div>
              <CopyButton text={selected.id} label="复制告警 ID" />
            </div>

            {/* Evidence Viewer Tabs + Interactive Detection Box Toggle + Zoom */}
            <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
              <div className="tabs" role="tablist">
                {selected.evidence?.full && (
                  <button
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={evidenceTab === 'full'}
                    onClick={() => setEvidenceTab('full')}
                  >
                    全景原图
                  </button>
                )}
                {selected.evidence?.annotated && (
                  <button
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={evidenceTab === 'annotated'}
                    onClick={() => setEvidenceTab('annotated')}
                  >
                    标注框图
                  </button>
                )}
                {selected.evidence?.strip && (
                  <button
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={evidenceTab === 'strip'}
                    onClick={() => setEvidenceTab('strip')}
                  >
                    时序 3 帧
                  </button>
                )}
                {(selected.evidence?.crops?.length ?? 0) > 0 && (
                  <button
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={evidenceTab === 'crops'}
                    onClick={() => setEvidenceTab('crops')}
                  >
                    目标特写 ({selected.evidence?.crops?.length})
                  </button>
                )}
              </div>

              {(evidenceTab === 'full' || evidenceTab === 'annotated') && (
                <div className="row" style={{ gap: 6 }}>
                  {(hasBoxCoords || (selected.evidence?.full && selected.evidence?.annotated)) && (
                    <button
                      type="button"
                      className="btn-sm"
                      aria-pressed={evidenceTab === 'annotated' || showOverlayBoxes}
                      onClick={handleToggleOverlayBoxes}
                      title="一键显示或隐藏检测框叠加"
                    >
                      {evidenceTab === 'annotated' || showOverlayBoxes ? (
                        <>
                          <EyeOff size={13} /> 隐藏检测框
                        </>
                      ) : (
                        <>
                          <Eye size={13} /> 显示检测框
                        </>
                      )}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn-sm ghost"
                    onClick={() => {
                      const cur = selected
                      closeDetail()
                      handleFindSimilar(cur)
                    }}
                    title="以该告警画面搜索相似告警（自动排除自身）"
                  >
                    <ImagePlus size={13} /> 找相似
                  </button>
                  <button
                    type="button"
                    className="btn-sm ghost"
                    onClick={() => void openMainLightbox()}
                    title="全屏放大查看（支持滚轮缩放与空格切图）"
                  >
                    <ZoomIn size={13} /> 全屏灯箱
                  </button>
                </div>
              )}
            </div>

            {evidenceTab === 'crops' ? (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
                  gap: 8,
                }}
              >
                {(selected.evidence?.crops ?? []).map((url, idx) => (
                  <div
                    key={`${url}-${idx}`}
                    style={{
                      position: 'relative',
                      borderRadius: 8,
                      overflow: 'hidden',
                      background: 'var(--stage-bg)',
                    }}
                  >
                    <EvidenceImg
                      src={url}
                      alt={`目标特写 ${idx + 1}`}
                      onClick={() => void openCropLightbox(url, idx)}
                      style={{
                        width: '100%',
                        height: 160,
                        objectFit: 'contain',
                        display: 'block',
                      }}
                    />
                  </div>
                ))}
              </div>
            ) : (
              <div
                style={{
                  position: 'relative',
                  width: '100%',
                  height: 310,
                  borderRadius: 10,
                  overflow: 'hidden',
                  background: 'var(--stage-bg)',
                }}
              >
                <EvidenceImg
                  src={
                    evidenceTab === 'annotated'
                      ? selected.evidence?.annotated
                      : evidenceTab === 'strip'
                        ? selected.evidence?.strip
                        : selected.evidence?.full
                  }
                  alt="证据画面"
                  onImageLoad={setNaturalSize}
                  onClick={() => void openMainLightbox()}
                  style={{
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain',
                    display: 'block',
                  }}
                />
                {(evidenceTab === 'full' || evidenceTab === 'annotated') &&
                  hasBoxCoords &&
                  drawerFrameW > 0 &&
                  drawerFrameH > 0 && (
                    <DetectionOverlay
                      detections={overlayDetections}
                      frameWidth={drawerFrameW}
                      frameHeight={drawerFrameH}
                      options={overlayOptions}
                      highlightedKey={hoveredDetKey}
                      compact
                    />
                  )}
                <button
                  type="button"
                  className="btn-sm"
                  onClick={() => void openMainLightbox()}
                  style={{
                    position: 'absolute',
                    right: 10,
                    bottom: 10,
                    background: 'rgba(12, 14, 22, 0.78)',
                    borderColor: 'rgba(255,255,255,0.2)',
                    color: '#fff',
                  }}
                >
                  <ZoomIn size={13} /> 点击放大
                </button>
              </div>
            )}

            {/* Small model vs VLM comparison */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 10 }}>
              <div className="surface" style={{ padding: 12 }}>
                <div className="row-between" style={{ marginBottom: 6 }}>
                  <span style={{ fontWeight: 600, fontSize: 13 }}>小模型初筛</span>
                  {hasBoxCoords && (
                    <span className="muted" style={{ fontSize: 11 }}>
                      悬停目标高亮画面框
                    </span>
                  )}
                </div>
                <div style={{ fontSize: 12.5 }} className="stack">
                  {selected.analysis_mode && (
                    <div>模式：{MODE_LABEL[selected.analysis_mode] ?? selected.analysis_mode}</div>
                  )}
                  {selected.engine && <div>引擎：{selected.engine}</div>}
                  <div>
                    插件/算法：
                    {selected.active_plugins && selected.active_plugins.length > 0
                      ? selected.active_plugins.join('、')
                      : selected.small_model.algorithm_id || '零样本巡检'}
                  </div>
                  {selected.trigger_route && (
                    <div>路由：{ROUTE_LABEL[selected.trigger_route] ?? selected.trigger_route}</div>
                  )}
                  {selected.decision_mode && (
                    <div>
                      融合：{DECISION_LABEL[selected.decision_mode] ?? selected.decision_mode}
                      {typeof selected.fused_score === 'number'
                        ? ` (${(selected.fused_score * 100).toFixed(1)}%)`
                        : ''}
                    </div>
                  )}
                  <div>最高置信度：{(selected.small_model.score * 100).toFixed(1)}%</div>
                  <div>目标数：{selected.small_model.detection_count}</div>

                  {selectedDetections.length > 0 && (
                    <div className="stack" style={{ gap: 4, marginTop: 4 }}>
                      {visibleDetections.map((d, i) => {
                        const rawLabel = d.label ?? 'target'
                        const boxKey =
                          d.track_id !== undefined
                            ? `t-${d.track_id}-${rawLabel}`
                            : `d-${i}-${rawLabel}`
                        const isHovered = hoveredDetKey === boxKey
                        return (
                          <div
                            key={`${boxKey}-${i}`}
                            onMouseEnter={() => {
                              setHoveredDetKey(boxKey)
                              if (
                                evidenceTab === 'full' &&
                                !showOverlayBoxes &&
                                Array.isArray(d.box) &&
                                d.box.length >= 4
                              ) {
                                setShowOverlayBoxes(true)
                              }
                            }}
                            onMouseLeave={() => setHoveredDetKey(null)}
                            style={{
                              fontSize: 12,
                              padding: '4px 8px',
                              borderRadius: 6,
                              cursor: 'pointer',
                              background: isHovered ? 'var(--accent-soft)' : 'var(--surface-2)',
                              color: isHovered ? 'var(--accent)' : 'var(--ink-2)',
                              border: `1px solid ${isHovered ? 'var(--accent)' : 'transparent'}`,
                              transition: 'background-color 120ms var(--ease), border-color 120ms var(--ease)',
                            }}
                          >
                            #{d.track_id ?? i + 1} {localizeLabel(d.label)} (
                            {((d.score ?? 0) * 100).toFixed(0)}%)
                            {d.dwell_sec ? ` · 停留 ${d.dwell_sec}s` : ''}
                          </div>
                        )
                      })}
                      {selectedDetections.length > 5 && (
                        <button
                          type="button"
                          className="ghost btn-sm"
                          style={{ alignSelf: 'flex-start', paddingInline: 6 }}
                          onClick={() => setShowAllDets((v) => !v)}
                        >
                          {showAllDets ? (
                            <>
                              <ChevronUp size={13} /> 收起目标列表
                            </>
                          ) : (
                            <>
                              <ChevronDown size={13} /> 展开全部 {selectedDetections.length} 个目标
                            </>
                          )}
                        </button>
                      )}
                    </div>
                  )}
                </div>
              </div>

              <div className="surface" style={{ padding: 12 }}>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 6 }}>大模型复核 (VLM)</div>
                {selected.vlm_review ? (
                  <div style={{ fontSize: 12.5 }} className="stack">
                    <div>模型：{selected.vlm_review.model}</div>
                    <div>
                      结论：{selected.vlm_review.confirmed ? '确认为真实异常' : '判定为误报干扰'}
                    </div>
                    <div>
                      耗时：{selected.vlm_review.latency_ms} ms · Tokens：
                      {selected.vlm_review.input_tokens + selected.vlm_review.output_tokens}
                    </div>
                    <div style={{ lineHeight: 1.5 }}>{selected.vlm_review.description}</div>
                    {selected.vlm_review.reason && (
                      <div className="muted" style={{ fontSize: 12 }}>
                        理由：{selected.vlm_review.reason}
                      </div>
                    )}
                    {selected.vlm_review.scene_tags && selected.vlm_review.scene_tags.length > 0 && (
                      <div className="alert-visual-tags" style={{ marginTop: 2 }}>
                        {uniqueTags(selected.vlm_review.scene_tags, 8).map((tag) => (
                          <span key={tag} className="alert-visual-tag">
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="muted" style={{ fontSize: 12 }}>
                    本次未调用 VLM（规则直出或过滤）
                  </div>
                )}
              </div>
            </div>

            {selected.visual_index &&
              (selected.visual_index.vlm_caption ||
                selected.visual_index.caption ||
                (selected.visual_index.tags?.length ?? 0) > 0 ||
                (selected.visual_index.person_attributes?.length ?? 0) > 0 ||
                (selected.visual_index.colors?.length ?? 0) > 0 ||
                (selected.visual_index.object_zh?.length ?? 0) > 0) && (
                <div className="drawer-section" aria-label="视觉检索特征">
                  <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
                    <span className="drawer-section-title">视觉检索特征</span>
                    <span className="muted" style={{ fontSize: 11 }}>
                      用于核验以文搜图匹配依据
                    </span>
                  </div>
                  {(() => {
                    const vlmCap = selected.visual_index.vlm_caption?.trim()
                    const baseCap = selected.visual_index.caption?.trim()
                    if (vlmCap) {
                      return (
                        <div className="stack" style={{ gap: 4 }}>
                          <div style={{ fontSize: 12.5, lineHeight: 1.5 }}>{vlmCap}</div>
                          {baseCap && baseCap !== vlmCap && (
                            <div className="muted" style={{ fontSize: 12, lineHeight: 1.45 }}>
                              {baseCap}
                            </div>
                          )}
                        </div>
                      )
                    }
                    if (baseCap) {
                      return <div style={{ fontSize: 12.5, lineHeight: 1.5 }}>{baseCap}</div>
                    }
                    return null
                  })()}
                  {(selected.visual_index.person_attributes?.length ?? 0) > 0 && (
                    <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                      {selected.visual_index.person_attributes!.map((attr, idx) => {
                        const summary = formatPersonAttr(attr)
                        if (!summary) return null
                        return (
                          <span key={idx} className="alert-visual-attr">
                            人员 #{idx + 1}：{summary}
                          </span>
                        )
                      })}
                    </div>
                  )}
                  {(() => {
                    const drawerTags = uniqueTags(
                      (selected.visual_index.tags?.length ?? 0) > 0
                        ? selected.visual_index.tags
                        : [
                            ...(selected.visual_index.colors ?? []),
                            ...(selected.visual_index.object_zh ?? []),
                          ],
                      16,
                    )
                    if (!drawerTags.length) return null
                    return (
                      <div className="alert-visual-tags">
                        {drawerTags.map((tag) => (
                          <span key={tag} className="alert-visual-tag">
                            {tag}
                          </span>
                        ))}
                      </div>
                    )
                  })()}
                </div>
              )}

            {selected.answer && (
              <div className="surface" style={{ padding: 12 }}>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>研判处置建议</div>
                <div style={{ fontSize: 12.5, whiteSpace: 'pre-wrap', lineHeight: 1.55 }}>
                  {selected.answer}
                </div>
              </div>
            )}

            {/* Human Triage & Data Flywheel feedback */}
            <div className="drawer-section" style={{ gap: 10 }}>
              <div className="row-between" style={{ flexWrap: 'wrap', gap: 6 }}>
                <span className="drawer-section-title">人工复核与数据飞轮反馈</span>
                <span className="muted" style={{ fontSize: 11 }}>
                  1 真警 · 2 误报 · 3 忽略 · ←/→ 切换
                </span>
              </div>

              <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="primary btn-sm"
                  disabled={selectedSubmitting}
                  onClick={() =>
                    void handleTriage(selected, 'confirmed', {
                      corrected_label: correctedLabel,
                      note,
                      fromDrawer: true,
                    })
                  }
                >
                  {selectedSubmitting && submittingAction[selected.id] === 'confirmed' ? (
                    <LoaderCircle size={14} className="animate-spin" />
                  ) : (
                    <CheckCircle2 size={14} />
                  )}
                  确认真警 (1)
                </button>
                <button
                  type="button"
                  className="btn-sm"
                  disabled={selectedSubmitting}
                  onClick={() =>
                    void handleTriage(selected, 'false_positive', {
                      corrected_label: correctedLabel,
                      note,
                      add_to_negative_memory: addMemory,
                      fromDrawer: true,
                    })
                  }
                >
                  {selectedSubmitting && submittingAction[selected.id] === 'false_positive' ? (
                    <LoaderCircle size={14} className="animate-spin" />
                  ) : (
                    <ShieldCheck size={14} />
                  )}
                  标记误报并反哺 (2)
                </button>
                <button
                  type="button"
                  className="ghost btn-sm"
                  disabled={selectedSubmitting}
                  onClick={() =>
                    void handleTriage(selected, 'ignored', {
                      note,
                      fromDrawer: true,
                    })
                  }
                >
                  {selectedSubmitting && submittingAction[selected.id] === 'ignored' ? (
                    <LoaderCircle size={14} className="animate-spin" />
                  ) : null}
                  忽略 (3)
                </button>
              </div>

              <CollapsibleSection
                title="修正类别与防误报说明"
                summary={
                  correctedLabel || note
                    ? [correctedLabel, note].filter(Boolean).join(' · ')
                    : '选填 · 展开配置飞轮标注与记忆选项'
                }
              >
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 8 }}>
                  <label className="field">
                    <span>修正目标类别</span>
                    <input
                      list="alert-label-presets"
                      value={correctedLabel}
                      onChange={(e) => setCorrectedLabel(e.target.value)}
                      placeholder="选择预设或输入如 no_helmet / fire"
                    />
                    <datalist id="alert-label-presets">
                      {LABEL_PRESETS.map((p) => (
                        <option key={p.value} value={p.value}>
                          {p.zh} ({p.value})
                        </option>
                      ))}
                    </datalist>
                  </label>
                  <label className="field">
                    <span>复核说明 / 防误报规则</span>
                    <input
                      value={note}
                      onChange={(e) => setNote(e.target.value)}
                      placeholder="如：右下角树影摇晃属误报"
                    />
                  </label>
                </div>

                <div className="row" style={{ gap: 5, flexWrap: 'wrap' }}>
                  {LABEL_PRESETS.map((p) => {
                    const active = correctedLabel.trim() === p.value
                    return (
                      <button
                        key={p.value}
                        type="button"
                        className={active ? 'accent-btn btn-sm pill' : 'ghost btn-sm pill'}
                        style={{
                          border: active ? undefined : '1px solid var(--sep)',
                          fontSize: 11.5,
                          minHeight: 26,
                          padding: '2px 9px',
                        }}
                        onClick={() => setCorrectedLabel(active ? '' : p.value)}
                      >
                        {p.zh} ({p.value})
                      </button>
                    )
                  })}
                </div>

                <div className="stack" style={{ gap: 4 }}>
                  <div className="row-between" style={{ flexWrap: 'wrap', gap: 10 }}>
                    <label className="row" style={{ gap: 8, fontSize: 12.5, cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={addMemory}
                        onChange={(e) => setAddMemory(e.target.checked)}
                      />
                      <span>标记误报时自动写入防误报提示记忆</span>
                    </label>

                    <label className="row" style={{ gap: 8, fontSize: 12.5, cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={autoAdvance}
                        onChange={(e) => setAutoAdvance(e.target.checked)}
                      />
                      <span>处置后自动跳转下一条</span>
                    </label>
                  </div>

                  {addMemory && !note.trim() && (
                    <small style={{ color: 'var(--warn)', paddingLeft: 23 }}>
                      复核说明留空时，将自动采用 VLM 复核理由生成防误报规则。
                    </small>
                  )}
                </div>
              </CollapsibleSection>
            </div>
          </div>
        </Drawer>
      )}

      {/* Fullscreen Image Lightbox */}
      {lightbox && (
        <ImageLightbox
          src={lightbox.src}
          alt={lightbox.alt}
          title={lightbox.title}
          altSrc={lightbox.altSrc}
          altLabel={lightbox.altLabel}
          origLabel={lightbox.origLabel}
          close={() => setLightbox(null)}
        />
      )}
    </div>
  )
}
