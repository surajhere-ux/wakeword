/**
 * Typed wrapper around the Flask API.
 *
 * Every call funnels through `request`, so errors surface as real exceptions
 * with the server's message rather than as silent `undefined`s in the UI.
 */

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public body?: unknown,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, {
      headers: init?.body instanceof FormData ? undefined : { 'Content-Type': 'application/json' },
      ...init,
    })
  } catch {
    throw new ApiError('Cannot reach the server. Is it still running?', 0)
  }

  const isJson = response.headers.get('content-type')?.includes('application/json')
  const body = isJson ? await response.json().catch(() => null) : null

  if (!response.ok) {
    const message =
      (body as { error?: string } | null)?.error ?? `${response.status} ${response.statusText}`
    throw new ApiError(message, response.status, body)
  }
  return body as T
}

const get = <T,>(path: string) => request<T>(path)
const post = <T,>(path: string, body?: unknown) =>
  request<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) })
const patch = <T,>(path: string, body: unknown) =>
  request<T>(path, { method: 'PATCH', body: JSON.stringify(body) })
const del = <T,>(path: string) => request<T>(path, { method: 'DELETE' })

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type ClipLabel = 'wake_word' | 'hard_negative' | 'background' | 'ignore' | 'unreviewed'

export interface DetectionEvent {
  timestamp: number
  confidence: number
  smoothed_confidence: number
  peak: number
  threshold: number
  time_str: string
  false_positive: boolean
}

export interface LiveStatus {
  is_running: boolean
  is_paused?: boolean
  phrase: string
  confidence: number
  smoothed: number
  threshold: number
  effective_threshold?: number
  armed?: boolean
  inference_ms?: number
  frames_processed?: number
  frames_skipped?: number
  uptime_s?: number
  provider?: string
  frontend_version?: number
  model_path?: string
  deploy_mode?: boolean
  capture_enabled?: boolean
  capture?: { saved: number; skipped: number; queued: number } | null
  vad?: {
    enabled: boolean
    open: boolean
    level_dbfs: number
    noise_floor_dbfs: number
    min_rms_dbfs: number
  }
  /** Percent of one core, so it can exceed 100 on a multi-core machine. */
  cpu_percent?: number | null
  /** The same figure as a share of the whole machine. */
  cpu_percent_machine?: number | null
  cpu_cores?: number
  provider_fallback?: {
    requested: string
    active: string
    reason: string | null
    fix: { summary: string; command: string; package: string } | null
  } | null
  // Optional on purpose: an idle tick is still a full payload, but typing these
  // as guaranteed is what let a partial one blank the whole interface.
  detections?: { total_detections: number; false_positives: number; fp_rate: number }
  recent_detections?: DetectionEvent[]
  mel?: number[][]
}

export interface Clip {
  clip_id: string
  audio_path: string
  content_hash: string | null
  recorded_at: string
  source: string
  contributor: string
  session_id: string
  wake_word: string
  candidate_type: string
  prompt: string | null
  smoothed_peak_score: number | null
  threshold: number | null
  score_trace: number[]
  duration_s: number | null
  rms_dbfs: number | null
  /** Which 1.5 s of this recording the model is trained on. */
  window_offset_s: number | null
  window_score: number | null
  window_source: 'model' | 'energy' | 'short' | 'manual' | null
  label: ClipLabel
  tags: string[]
  label_source: string | null
  source_pack: string | null
  notes: string | null
  legacy_label?: string | null
}

export interface ClipPage {
  items: Clip[]
  total: number
  offset: number
  limit: number
}

export interface ClipStats {
  total: number
  by_label: Record<ClipLabel, number>
  by_contributor: Record<string, number>
  by_source: Record<string, number>
  positives: number
  negatives: number
  neg_pos_ratio: number | null
  unreviewed: number
  needs_window_check?: number
  total_duration_s: number
  contributors_detail?: ContributorRow[]
  packs?: unknown[]
}

export interface ContributorRow {
  name: string
  clips: number
  wake_word: number
  unreviewed: number
  first_seen: string
  last_seen: string
}

export interface Prompt {
  text: string
  label: ClipLabel
  tags: string[]
  seconds: number
  repeat: number
  hint: string
}

export interface Template {
  id: string
  name: string
  description: string
  recommended: boolean
  prompts: Prompt[]
}

export type SessionKind = 'guided' | 'continuous' | 'live_capture' | 'imported'

export interface RecordingSession {
  session_id: string
  name: string
  kind: SessionKind
  contributor: string
  wake_word: string
  template_id: string | null
  started_at: string
  ended_at: string | null
  notes: string
  open: boolean
  clip_count: number
  duration_s: number
  unreviewed: number
  by_label: Record<ClipLabel, number>
}

export interface Job {
  id: string
  type: string
  title: string
  params: Record<string, unknown>
  status: 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'
  progress: number
  step: string
  message: string
  logs?: string[]
  metrics: { epochs?: EpochMetric[] } & Record<string, unknown[]>
  result: unknown
  error: string | null
  elapsed: number
  started_at: number | null
  finished_at: number | null
}

export interface EpochMetric {
  epoch: number
  loss: number
  val_loss: number
  accuracy: number
  val_accuracy: number
  auc: number
  val_auc: number
  lr: number
  seconds: number
}

export interface ModelVersion {
  id: string
  name: string
  created_at: number
  created_str: string
  wake_word: string
  path: string
  size_kb: number
  metrics: Record<string, number | number[][]>
  dataset: Record<string, unknown>
  notes: string
  active: boolean
  exists: boolean
  realworld?: RealWorldEval
}

export interface SweepRow {
  threshold: number
  false_accepts: number
  false_accepts_per_hour: number | null
  recall: number | null
  detected: number
  positives: number
  background_hours: number
}

export interface RealWorldEval {
  model: string
  sweep: SweepRow[]
  recommended_threshold: number
  recall_at_recommended: number | null
  false_accepts_per_hour: number | null
  /** False when no threshold got under one false trigger per hour. */
  meets_target?: boolean
  background_clips: number
  positive_clips: number
  background_hours: number
}

export interface NetworkInfo {
  scheme: string
  port: number
  local: string
  lan: string
  all: string[]
  secure_context: boolean
  microphone_warning: string | null
  qr: string | null
  https_enabled: boolean
}

export interface PackSummary {
  name: string
  size_mb: number
  modified: number
  contributor?: string
  clip_count?: number
  wake_word?: string
  label_counts?: Record<string, number>
  error?: string
}

export interface ProviderProbe {
  available: boolean
  usable: boolean | null
  reason?: string
  missing_library?: string | null
  fix?: { summary: string; command: string; package: string; download_mb: number } | null
}

export interface GpuReport {
  platform: string
  onnxruntime: {
    installed: boolean
    version?: string
    expects_cuda_major?: number | null
    has_cuda_provider?: boolean
  }
  torch: { version: string; cuda_available: boolean; device: string | null } | null
  torch_cuda_major: number | null
  cuda: ProviderProbe
  directml: ProviderProbe
  training_uses_gpu: boolean
  inference_gpu_usable: boolean
  advice: string
  configured_provider: string
}

export interface CollectorStatus {
  pyinstaller_installed: boolean
  ui_built: boolean
  artifact: { name: string; size_mb: number; built_at: number; path: string } | null
  output_dir: string
  install_hint: string
}

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

export const api = {
  health: () => get<{ ok: boolean; ui_built: boolean }>('/api/health'),
  collectorInfo: () =>
    get<{ mode: string; wake_word: string; contributor: string; work_dir: string }>(
      '/api/collector/info',
    ),

  live: {
    status: () => get<LiveStatus>('/api/live/status'),
    start: () => post<LiveStatus>('/api/live/start'),
    stop: () => post<{ is_running: boolean }>('/api/live/stop'),
    pause: (paused: boolean) => post<{ is_paused: boolean }>('/api/live/pause', { paused }),
    setThreshold: (value: number, persist = false) =>
      post<{ threshold: number }>('/api/live/threshold', { value, persist }),
    deployMode: (enabled: boolean) =>
      post<{ deploy_mode: boolean }>('/api/live/deploy-mode', { enabled }),
    setCapture: (enabled: boolean) =>
      post<{ capture_enabled: boolean }>('/api/live/capture', { enabled }),
    falsePositive: () => post<{ labelled_clip: string | null }>('/api/live/false-positive'),
    confirm: () => post<{ labelled_clip: string | null }>('/api/live/confirm'),
    devices: () =>
      get<{ devices: { index: number; name: string; channels: number }[]; selected: number | null }>(
        '/api/live/devices',
      ),
    setDevice: (index: number | null) => post<{ selected: number | null }>('/api/live/device', { index }),
    resetStats: () => post('/api/live/reset-stats'),
  },

  data: {
    vocabulary: () =>
      get<{
        labels: ClipLabel[]
        tags: string[]
        candidate_types: string[]
        label_help: Record<ClipLabel, string>
      }>('/api/data/vocabulary'),
    clips: (params: Record<string, string | number | undefined>) => {
      const query = new URLSearchParams()
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== '') query.set(key, String(value))
      })
      return get<ClipPage>(`/api/data/clips?${query}`)
    },
    stats: () => get<ClipStats>('/api/data/stats'),
    label: (clipId: string, label: ClipLabel, tags?: string[]) =>
      post<{ ok: boolean }>(`/api/data/clips/${clipId}/label`, { label, tags }),
    bulkLabel: (clipIds: string[], label: ClipLabel, tags?: string[]) =>
      post<{ updated: number }>('/api/data/clips/bulk-label', { clip_ids: clipIds, label, tags }),
    undo: () => post<{ reverted: number; label?: string }>('/api/data/undo'),
    remove: (clipId: string) => del<{ ok: boolean }>(`/api/data/clips/${clipId}`),
    setWindow: (clipId: string, offsetS: number) =>
      post<{ ok: boolean; offset_s: number }>(`/api/data/clips/${clipId}/window`, {
        offset_s: offsetS,
      }),
    waveform: (clipId: string) =>
      get<{ peaks: number[]; duration_s: number }>(`/api/data/waveform/${clipId}`),
    audioUrl: (clipId: string) => `/api/data/audio/${clipId}`,
    backfill: () => post<Job>('/api/data/maintenance/backfill'),
    relocate: (onlyGuessed = true) =>
      post<Job>('/api/data/maintenance/relocate', { only_guessed: onlyGuessed }),
    prune: () => post<{ removed: number }>('/api/data/maintenance/prune'),
  },

  record: {
    templates: () =>
      get<{ wake_word: string; templates: Template[]; contributor: string }>(
        '/api/record/templates',
      ),
    session: (body: {
      session_id?: string
      contributor?: string
      name?: string
      kind?: SessionKind
      template_id?: string
    }) => post<RecordingSession>('/api/record/session', body),
    upload: (form: FormData) =>
      request<{ clip_id: string | null; duplicate?: boolean; duration_s?: number }>(
        '/api/record/upload',
        { method: 'POST', body: form },
      ),
    serverMic: (body: Record<string, unknown>) =>
      post<{ clip_id?: string; duplicate?: boolean; error?: string }>('/api/record/server-mic', body),
    collectionMode: (body: Record<string, unknown>) => post('/api/record/collection-mode', body),
  },

  sessions: {
    list: (kinds?: SessionKind[]) =>
      get<{ sessions: RecordingSession[]; kinds: SessionKind[] }>(
        `/api/sessions${kinds?.length ? `?kinds=${kinds.join(',')}` : ''}`,
      ),
    create: (body: { name?: string; kind?: SessionKind; contributor?: string }) =>
      post<RecordingSession>('/api/sessions', body),
    end: (id: string) => post<RecordingSession>(`/api/sessions/${id}/end`),
    rename: (id: string, name: string) =>
      patch<RecordingSession>(`/api/sessions/${id}`, { name }),
    labelAll: (id: string, label: ClipLabel, onlyUnreviewed = true) =>
      post<{ updated: number; session: RecordingSession }>(`/api/sessions/${id}/label-all`, {
        label,
        only_unreviewed: onlyUnreviewed,
      }),
    remove: (id: string, deleteClips = false) =>
      del<{ clips_deleted: number; clips_kept: number }>(
        `/api/sessions/${id}?delete_clips=${deleteClips}`,
      ),
  },

  train: {
    environment: () =>
      get<{
        torch_version: string
        cuda_available: boolean
        device: string
        amp_enabled: boolean
        gpu_name?: string
        gpu_memory_gb?: number
      }>('/api/train/environment'),
    datasetInfo: () => get<Record<string, unknown> & { exists: boolean }>('/api/train/dataset-info'),
    noise: () =>
      get<{ files: number; from_clips: number; imported: number; total_duration_s: number }>(
        '/api/train/noise',
      ),
    importNoise: (paths: string[]) =>
      post<{ added: number; failed: number }>('/api/train/noise/import', { paths }),
    submit: (type: string, params?: Record<string, unknown>) => post<Job>(`/api/train/${type}`, params),
    jobs: () => get<{ jobs: Job[] }>('/api/train/jobs'),
    job: (id: string) => get<Job>(`/api/train/jobs/${id}`),
    cancel: (id: string) => post<{ cancelled: boolean }>(`/api/train/jobs/${id}/cancel`),
  },

  models: {
    list: () =>
      get<{
        versions: ModelVersion[]
        active_id: string | null
        active_model: Record<string, unknown> | null
        detector_model: string | null
      }>('/api/models'),
    get: (id: string) => get<ModelVersion>(`/api/models/${id}`),
    activate: (id: string) => post<{ activated: ModelVersion }>(`/api/models/${id}/activate`),
    update: (id: string, body: { name?: string; notes?: string }) =>
      patch<ModelVersion>(`/api/models/${id}`, body),
    remove: (id: string) => del<{ deleted: boolean }>(`/api/models/${id}`),
    applyThreshold: (threshold: number) =>
      post<{ threshold: number }>('/api/models/threshold/apply', { threshold }),
    plotUrl: (name: string, version?: string) =>
      `/api/models/plots/${name}${version ? `?version=${version}` : ''}`,
    downloadUrl: (id: string) => `/api/models/${id}/download`,
  },

  share: {
    network: () => get<NetworkInfo>('/api/share/network'),
    toggleHttps: (enabled: boolean) =>
      post<{ https: boolean; message: string }>('/api/share/https', { enabled }),
    packs: () => get<{ packs: PackSummary[]; imported: unknown[] }>('/api/share/packs'),
    export: (params: Record<string, unknown>) => post<Job>('/api/share/export', params),
    inspect: (form: FormData) =>
      request<Record<string, unknown> & { staged_path: string; wake_word_matches: boolean }>(
        '/api/share/inspect',
        { method: 'POST', body: form },
      ),
    import: (params: Record<string, unknown>) => post<Job>('/api/share/import', params),
    deletePack: (name: string) => del(`/api/share/packs/${encodeURIComponent(name)}`),
    downloadUrl: (name: string) => `/api/share/packs/${encodeURIComponent(name)}/download`,
    collector: () => get<CollectorStatus>('/api/share/collector'),
    buildCollector: () => post<Job>('/api/share/collector/build'),
    contributors: () => get<{ contributors: ContributorRow[] }>('/api/share/contributors'),
  },

  settings: {
    read: () => get<{ config: Record<string, any>; config_path: string }>('/api/settings'),
    patch: (body: Record<string, unknown>) =>
      patch<{ config: Record<string, any>; restart_required: boolean }>('/api/settings', body),
    changeWakeWord: (phrase: string, archive = true) =>
      post<{
        phrase: string
        previous: string
        archived: string[]
        next_steps: string[]
        note: string
      }>('/api/settings/wake-word', { phrase, archive }),
    diagnostics: () => get<Record<string, any>>('/api/settings/diagnostics'),
    gpu: () => get<GpuReport>('/api/settings/gpu'),
    repairGpu: () => post<Job>('/api/settings/gpu/repair'),
    reset: (what: string, confirm = false) =>
      post<Record<string, unknown>>('/api/settings/reset', { what, confirm }),
  },
}
