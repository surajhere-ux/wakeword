import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, type Clip, type ClipLabel, type ClipStats, type RecordingSession } from '@/lib/api'
import { clsx, duration, LABEL_STYLES, relativeTime, REVIEW_LABELS } from '@/lib/format'
import { SessionList } from '@/pages/OpenMic'
import { Waveform, type WindowMarker } from '@/components/viz'
import {
  Badge,
  Button,
  Callout,
  Card,
  EmptyState,
  Input,
  SegmentedControl,
  Select,
  Spinner,
  StatTile,
  useToast,
} from '@/components/ui'

type Mode = 'review' | 'browse' | 'sessions'

const PAGE_SIZE = 40

/** The model's input window. Everything outside it is not trained on. */
const WINDOW_SECONDS = 1.51

/** `#/data?session=<id>` deep-links straight into one recording session. */
function sessionFromHash(): string {
  const query = window.location.hash.split('?')[1]
  return query ? (new URLSearchParams(query).get('session') ?? '') : ''
}

export function DataPage({ collectorMode = false }: { collectorMode?: boolean }) {
  const { notify } = useToast()
  const [mode, setMode] = useState<Mode>(() => (sessionFromHash() ? 'browse' : 'review'))
  const [stats, setStats] = useState<ClipStats | null>(null)

  const [filterLabels, setFilterLabels] = useState<string>('unreviewed')
  const [filterContributor, setFilterContributor] = useState<string>('')
  const [filterTag, setFilterTag] = useState<string>('')
  const [filterSession, setFilterSession] = useState<string>(sessionFromHash)
  const [filterWindowSource, setFilterWindowSource] = useState<string>('')
  const [search, setSearch] = useState('')
  const [sessions, setSessions] = useState<RecordingSession[]>([])

  const [clips, setClips] = useState<Clip[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [cursor, setCursor] = useState(0)
  const [selected, setSelected] = useState<Set<string>>(new Set())

  const loadStats = useCallback(() => {
    api.data.stats().then(setStats).catch(() => undefined)
  }, [])

  const loadClips = useCallback(async () => {
    setLoading(true)
    try {
      const page = await api.data.clips({
        labels: mode === 'review' ? 'unreviewed' : filterLabels,
        contributors: filterContributor || undefined,
        tags: filterTag || undefined,
        sessions: filterSession || undefined,
        window_sources: filterWindowSource || undefined,
        search: search || undefined,
        limit: PAGE_SIZE,
        offset: 0,
      })
      setClips(page.items)
      setTotal(page.total)
      setCursor(0)
      setSelected(new Set())
    } catch (error) {
      notify((error as Error).message, 'error')
    } finally {
      setLoading(false)
    }
  }, [mode, filterLabels, filterContributor, filterTag, filterSession,
      filterWindowSource, search, notify])

  useEffect(() => {
    loadStats()
    api.sessions
      .list()
      .then((result) => setSessions(result.sessions))
      .catch(() => undefined)
  }, [loadStats])

  useEffect(() => {
    const timer = window.setTimeout(loadClips, search ? 300 : 0)
    return () => window.clearTimeout(timer)
  }, [loadClips, search])

  const applyLabel = useCallback(
    async (clip: Clip, label: ClipLabel, advance = true) => {
      try {
        await api.data.label(clip.clip_id, label)
        setClips((current) =>
          current.map((item) => (item.clip_id === clip.clip_id ? { ...item, label } : item)),
        )
        if (mode === 'review' && advance) setCursor((index) => index + 1)
        loadStats()
      } catch (error) {
        notify((error as Error).message, 'error')
      }
    },
    [mode, loadStats, notify],
  )

  const undo = useCallback(async () => {
    const result = await api.data.undo()
    if (result.reverted) {
      notify(`Undid ${result.reverted} label${result.reverted === 1 ? '' : 's'}`)
      setCursor((index) => Math.max(0, index - 1))
      void loadClips()
      loadStats()
    } else {
      notify('Nothing to undo')
    }
  }, [loadClips, loadStats, notify])

  return (
    <div className="space-y-4">
      {stats && <StatsRow stats={stats} />}

      {!!stats?.needs_window_check && (
        <Callout
          tone="warn"
          title={`${stats.needs_window_check} wake-word clip${stats.needs_window_check === 1 ? '' : 's'} could not be located`}
          action={
            <div className="flex gap-2">
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  setFilterWindowSource('energy')
                  setFilterLabels('wake_word')
                  setFilterSession('')
                  setMode('browse')
                }}
              >
                Show them
              </Button>
              <Button
                size="sm"
                variant="ghost"
                onClick={async () => {
                  await api.data.relocate()
                  notify('Looking again with the current model')
                }}
              >
                Try again
              </Button>
            </div>
          }
        >
          Your recordings are several seconds long, but the model trains on a 1.5-second window,
          so the wake word has to be found inside each one. In these it could not be found, so
          the loudest moment was used instead. Play them: if a clip has no wake word in it, that
          window is teaching the model that ordinary noise counts as one — relabel the clip, or
          drag its window onto the right moment. <strong>Try again</strong> re-checks them with
          the model you have now, which is worth doing after training.
        </Callout>
      )}

      {stats && stats.neg_pos_ratio != null && stats.neg_pos_ratio < 1.5 && (
        <Callout tone="warn" title="Not enough negatives">
          You have {stats.neg_pos_ratio.toFixed(1)} negative clips per wake-word clip. An
          always-on detector needs roughly 3:1 or it fires on everything. Record a “Music &amp;
          TV” session to fix this quickly.
        </Callout>
      )}

      <div className="flex flex-wrap items-center gap-2">
        <SegmentedControl
          value={mode}
          onChange={setMode}
          options={[
            { value: 'review', label: `Review${stats?.unreviewed ? ` (${stats.unreviewed})` : ''}` },
            { value: 'browse', label: 'Browse all' },
            { value: 'sessions', label: 'Sessions' },
          ]}
        />
        <div className="flex-1" />
        <Button size="sm" variant="ghost" onClick={undo}>
          Undo
        </Button>
        {!collectorMode && (
          <Button
            size="sm"
            variant="ghost"
            onClick={async () => {
              await api.data.backfill()
              notify('Scanning clips in the background')
            }}
          >
            Rescan files
          </Button>
        )}
      </div>

      {mode === 'sessions' ? (
        <Card
          title="Recording sessions"
          subtitle="Each sitting at the microphone, grouped so you can judge it in one go"
        >
          <SessionList
            onOpen={(session) => {
              setFilterSession(session.session_id)
              setFilterLabels('')
              setMode('browse')
            }}
          />
        </Card>
      ) : mode === 'review' ? (
        <ReviewMode
          clips={clips}
          cursor={cursor}
          setCursor={setCursor}
          loading={loading}
          total={total}
          onLabel={applyLabel}
          onUndo={undo}
          onReload={loadClips}
        />
      ) : (
        <BrowseMode
          clips={clips}
          total={total}
          loading={loading}
          stats={stats}
          selected={selected}
          setSelected={setSelected}
          sessions={sessions}
          filters={{
            filterLabels,
            filterContributor,
            filterTag,
            filterSession,
            filterWindowSource,
            search,
          }}
          setFilters={{
            setFilterLabels,
            setFilterContributor,
            setFilterTag,
            setFilterSession,
            setFilterWindowSource,
            setSearch,
          }}
          onLabel={applyLabel}
          onLabelSession={async (sessionId, label) => {
            const result = await api.sessions.labelAll(sessionId, label)
            notify(`${result.updated} clip${result.updated === 1 ? '' : 's'} labelled`, 'success')
            void loadClips()
            loadStats()
            api.sessions.list().then((r) => setSessions(r.sessions)).catch(() => undefined)
          }}
          onBulk={async (label) => {
            const ids = [...selected]
            if (!ids.length) return
            await api.data.bulkLabel(ids, label)
            notify(`Labelled ${ids.length} clips`)
            setSelected(new Set())
            void loadClips()
            loadStats()
          }}
          onReload={loadClips}
        />
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------

function StatsRow({ stats }: { stats: ClipStats }) {
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
      <StatTile label="Clips" value={stats.total} hint={duration(stats.total_duration_s)} />
      <StatTile label="Wake word" value={stats.by_label.wake_word} tone="good" />
      <StatTile label="Not it" value={stats.by_label.hard_negative} />
      <StatTile label="Background" value={stats.by_label.background} hint="also used as noise" />
      <StatTile
        label="To review"
        value={stats.unreviewed}
        tone={stats.unreviewed > 0 ? 'warn' : 'neutral'}
      />
      <StatTile
        label="Neg : pos"
        value={stats.neg_pos_ratio != null ? `${stats.neg_pos_ratio}:1` : '—'}
        tone={stats.neg_pos_ratio != null && stats.neg_pos_ratio >= 2.5 ? 'good' : 'warn'}
        hint="aim for 3:1"
      />
    </div>
  )
}

// ---------------------------------------------------------------------------
// Review: one clip at a time, keyboard driven
// ---------------------------------------------------------------------------

function ReviewMode({
  clips,
  cursor,
  setCursor,
  loading,
  total,
  onLabel,
  onUndo,
  onReload,
}: {
  clips: Clip[]
  cursor: number
  setCursor: (updater: (index: number) => number) => void
  loading: boolean
  total: number
  onLabel: (clip: Clip, label: ClipLabel) => void
  onUndo: () => void
  onReload: () => void
}) {
  const clip = clips[cursor]
  const audioRef = useRef<HTMLAudioElement>(null)

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement) return
      if (!clip) return

      const label = REVIEW_LABELS.find((name) => LABEL_STYLES[name].key === event.key)
      if (label) {
        event.preventDefault()
        onLabel(clip, label)
        return
      }
      if (event.key === ' ') {
        event.preventDefault()
        const audio = audioRef.current
        if (audio) audio.paused ? void audio.play() : audio.pause()
      }
      if (event.key === 'ArrowRight') setCursor((index) => index + 1)
      if (event.key === 'ArrowLeft') setCursor((index) => Math.max(0, index - 1))
      if (event.key === 'u') onUndo()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [clip, onLabel, onUndo, setCursor])

  if (loading) {
    return (
      <Card>
        <div className="flex justify-center py-16">
          <Spinner className="size-6 text-muted" />
        </div>
      </Card>
    )
  }

  if (!clips.length) {
    return (
      <Card>
        <EmptyState
          icon="✓"
          title="Nothing left to review"
          description="Every clip has been judged. Record more, or import a pack from someone else."
          action={
            <Button variant="secondary" onClick={onReload}>
              Check again
            </Button>
          }
        />
      </Card>
    )
  }

  if (!clip) {
    return (
      <Card>
        <EmptyState
          icon="✓"
          title={`Reviewed all ${clips.length} in this batch`}
          description={total > clips.length ? `${total - clips.length} more are waiting.` : undefined}
          action={
            <Button variant="primary" onClick={onReload}>
              Load the next batch
            </Button>
          }
        />
      </Card>
    )
  }

  return (
    <Card padded={false}>
      <div className="p-4 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center gap-2 text-[11px] text-muted">
          <Badge>{clip.candidate_type.replace(/_/g, ' ')}</Badge>
          {clip.contributor !== 'me' && <Badge>from {clip.contributor}</Badge>}
          {clip.tags.map((tag) => (
            <Badge key={tag}>{tag}</Badge>
          ))}
          <span className="ml-auto">{relativeTime(clip.recorded_at)}</span>
        </div>

        {clip.prompt && (
          <p className="mb-3 text-sm">
            <span className="text-muted">Prompt: </span>
            <span className="font-medium">{clip.prompt}</span>
          </p>
        )}

        {clip.notes && <p className="mb-3 text-xs text-secondary italic">{clip.notes}</p>}

        <ClipPlayer clip={clip} audioRef={audioRef} autoPlay />

        <div className="mt-5">
          <p className="mb-2 text-center text-xs text-muted">What is in this clip?</p>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {REVIEW_LABELS.map((label) => {
              const style = LABEL_STYLES[label]
              return (
                <button
                  key={label}
                  onClick={() => onLabel(clip, label)}
                  className={clsx(
                    'flex flex-col items-center gap-1 rounded-xl border px-2 py-3 text-xs font-semibold transition-colors',
                    style.button,
                  )}
                >
                  <span>{style.name}</span>
                  <kbd className="rounded bg-black/20 px-1.5 text-[10px] font-normal">
                    {style.key}
                  </kbd>
                </button>
              )
            })}
          </div>
        </div>
      </div>

      <footer className="flex items-center justify-between border-t border-[var(--border-subtle)] px-4 py-2.5 text-[11px] text-muted sm:px-6">
        <span>
          {cursor + 1} of {clips.length} loaded · {total} total
        </span>
        <span className="hidden sm:inline">space plays · 1-4 label · ← → move · u undo</span>
      </footer>
    </Card>
  )
}

// ---------------------------------------------------------------------------
// Browse: grid with filters and bulk actions
// ---------------------------------------------------------------------------

function BrowseMode({
  clips,
  total,
  loading,
  stats,
  selected,
  setSelected,
  sessions,
  filters,
  setFilters,
  onLabel,
  onLabelSession,
  onBulk,
  onReload,
}: {
  clips: Clip[]
  total: number
  loading: boolean
  stats: ClipStats | null
  selected: Set<string>
  setSelected: (value: Set<string>) => void
  sessions: RecordingSession[]
  filters: {
    filterLabels: string
    filterContributor: string
    filterTag: string
    filterSession: string
    filterWindowSource: string
    search: string
  }
  setFilters: {
    setFilterLabels: (value: string) => void
    setFilterContributor: (value: string) => void
    setFilterTag: (value: string) => void
    setFilterSession: (value: string) => void
    setFilterWindowSource: (value: string) => void
    setSearch: (value: string) => void
  }
  onLabel: (clip: Clip, label: ClipLabel, advance?: boolean) => void
  onLabelSession: (sessionId: string, label: ClipLabel) => void
  onBulk: (label: ClipLabel) => void
  onReload: () => void
}) {
  const contributors = useMemo(
    () => Object.keys(stats?.by_contributor ?? {}),
    [stats],
  )
  const activeSession = sessions.find((s) => s.session_id === filters.filterSession) ?? null

  return (
    <div className="space-y-3">
      <Card padded={false}>
        <div className="grid gap-2 p-3 sm:grid-cols-2 lg:grid-cols-3">
          <Select
            value={filters.filterLabels}
            onChange={(event) => setFilters.setFilterLabels(event.target.value)}
          >
            <option value="">All labels</option>
            {(Object.keys(LABEL_STYLES) as ClipLabel[]).map((label) => (
              <option key={label} value={label}>
                {LABEL_STYLES[label].name} ({stats?.by_label[label] ?? 0})
              </option>
            ))}
          </Select>

          <Select
            value={filters.filterContributor}
            onChange={(event) => setFilters.setFilterContributor(event.target.value)}
          >
            <option value="">Everyone</option>
            {contributors.map((name) => (
              <option key={name} value={name}>
                {name} ({stats?.by_contributor[name]})
              </option>
            ))}
          </Select>

          <Select
            value={filters.filterTag}
            onChange={(event) => setFilters.setFilterTag(event.target.value)}
          >
            <option value="">Any tag</option>
            {['music', 'tv', 'other_speech', 'silence', 'far_field', 'whisper', 'noisy'].map(
              (tag) => (
                <option key={tag} value={tag}>
                  {tag.replace(/_/g, ' ')}
                </option>
              ),
            )}
          </Select>

          <Select
            value={filters.filterSession}
            onChange={(event) => setFilters.setFilterSession(event.target.value)}
          >
            <option value="">Any session</option>
            {sessions.map((session) => (
              <option key={session.session_id} value={session.session_id}>
                {session.name} ({session.clip_count})
              </option>
            ))}
          </Select>

          <Select
            value={filters.filterWindowSource}
            onChange={(event) => setFilters.setFilterWindowSource(event.target.value)}
          >
            <option value="">Any window</option>
            <option value="model">Wake word found</option>
            <option value="energy">Needs checking</option>
            <option value="manual">Set by hand</option>
          </Select>

          <Input
            placeholder="Search prompts and notes…"
            value={filters.search}
            onChange={(event) => setFilters.setSearch(event.target.value)}
          />
        </div>

        {activeSession && (
          <div className="flex flex-wrap items-center gap-2 border-t border-[var(--border-subtle)] px-3 py-2.5">
            <span className="text-xs">
              Showing <strong>{activeSession.name}</strong> — {activeSession.clip_count} clips,{' '}
              {duration(activeSession.duration_s)}
            </span>
            <div className="flex-1" />
            {activeSession.unreviewed > 0 &&
              REVIEW_LABELS.map((label) => (
                <Button
                  key={label}
                  size="sm"
                  variant="secondary"
                  onClick={() => onLabelSession(activeSession.session_id, label)}
                >
                  All {LABEL_STYLES[label].short}
                </Button>
              ))}
            <Button size="sm" variant="ghost" onClick={() => setFilters.setFilterSession('')}>
              Clear
            </Button>
          </div>
        )}
      </Card>

      {selected.size > 0 && (
        <div className="surface sticky top-16 z-20 flex flex-wrap items-center gap-2 p-2.5 lg:top-4">
          <span className="px-1 text-xs font-medium">{selected.size} selected</span>
          <div className="flex-1" />
          {REVIEW_LABELS.map((label) => (
            <Button key={label} size="sm" variant="secondary" onClick={() => onBulk(label)}>
              <span className={clsx('size-2 rounded-full', LABEL_STYLES[label].dot)} />
              {LABEL_STYLES[label].short}
            </Button>
          ))}
          <Button size="sm" variant="ghost" onClick={() => setSelected(new Set())}>
            Clear
          </Button>
        </div>
      )}

      {loading ? (
        <Card>
          <div className="flex justify-center py-16">
            <Spinner className="size-6 text-muted" />
          </div>
        </Card>
      ) : !clips.length ? (
        <Card>
          <EmptyState
            title="No clips match"
            description="Try widening the filters."
            action={
              <Button variant="secondary" onClick={onReload}>
                Reload
              </Button>
            }
          />
        </Card>
      ) : (
        <>
          <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
            {clips.map((clip) => (
              <ClipCard
                key={clip.clip_id}
                clip={clip}
                selected={selected.has(clip.clip_id)}
                onToggle={() => {
                  const next = new Set(selected)
                  next.has(clip.clip_id) ? next.delete(clip.clip_id) : next.add(clip.clip_id)
                  setSelected(next)
                }}
                onLabel={(label) => onLabel(clip, label, false)}
              />
            ))}
          </div>
          <p className="text-center text-[11px] text-muted">
            Showing {clips.length} of {total}
          </p>
        </>
      )}
    </div>
  )
}

function ClipCard({
  clip,
  selected,
  onToggle,
  onLabel,
}: {
  clip: Clip
  selected: boolean
  onToggle: () => void
  onLabel: (label: ClipLabel) => void
}) {
  const style = LABEL_STYLES[clip.label]

  return (
    <div
      className={clsx(
        'surface p-3 transition-colors',
        selected && 'border-accent-500 ring-1 ring-accent-500',
      )}
    >
      <div className="mb-2 flex items-center gap-2">
        <input
          type="checkbox"
          checked={selected}
          onChange={onToggle}
          className="size-4 shrink-0 accent-[var(--color-accent-500)]"
        />
        <Badge className={style.chip}>{style.short}</Badge>
        <span className="truncate text-[11px] text-muted">
          {clip.contributor !== 'me' ? clip.contributor : clip.candidate_type.replace(/_/g, ' ')}
        </span>
        <span className="ml-auto shrink-0 text-[11px] text-muted">
          {duration(clip.duration_s)}
        </span>
      </div>

      <ClipPlayer clip={clip} compact />

      {clip.prompt && <p className="mt-2 truncate text-[11px] text-muted">{clip.prompt}</p>}

      <div className="mt-2 flex gap-1">
        {REVIEW_LABELS.map((label) => (
          <button
            key={label}
            onClick={() => onLabel(label)}
            title={LABEL_STYLES[label].name}
            className={clsx(
              'h-6 flex-1 rounded-md border text-[10px] font-semibold transition-colors',
              clip.label === label
                ? LABEL_STYLES[label].button
                : 'border-[var(--border-subtle)] text-muted hover:border-[var(--border-strong)]',
            )}
          >
            {LABEL_STYLES[label].short}
          </button>
        ))}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------

function ClipPlayer({
  clip,
  compact,
  autoPlay,
  audioRef,
}: {
  clip: Clip
  compact?: boolean
  autoPlay?: boolean
  audioRef?: React.RefObject<HTMLAudioElement>
}) {
  const [peaks, setPeaks] = useState<number[]>([])
  const [progress, setProgress] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [clipSeconds, setClipSeconds] = useState(0)
  const [offset, setOffset] = useState(clip.window_offset_s ?? 0)
  const internalRef = useRef<HTMLAudioElement>(null)
  const audio = audioRef ?? internalRef

  useEffect(() => {
    let cancelled = false
    setPeaks([])
    setProgress(0)
    setOffset(clip.window_offset_s ?? 0)
    api.data
      .waveform(clip.clip_id)
      .then((result) => {
        if (cancelled) return
        setPeaks(result.peaks)
        setClipSeconds(result.duration_s)
      })
      .catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [clip.clip_id, clip.window_offset_s])

  // Only positives need a window: for a negative every part of the clip is a
  // valid negative, so all of it is used and there is nothing to choose.
  // Gated on the clip having actually been located, so the collector -- which
  // has no model and never locates anything -- shows no control at all rather
  // than a slider claiming the wake word could not be found.
  const showWindow =
    clip.label === 'wake_word' &&
    clipSeconds > WINDOW_SECONDS &&
    clip.window_source != null
  const marker: WindowMarker | null = showWindow
    ? {
        start: Math.min(offset / clipSeconds, 1),
        width: WINDOW_SECONDS / clipSeconds,
        confident: clip.window_source === 'model' || clip.window_source === 'manual',
      }
    : null

  useEffect(() => {
    if (autoPlay && audio.current) {
      audio.current.play().catch(() => undefined)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clip.clip_id, autoPlay])

  return (
    <div className="flex items-center gap-2.5">
      <button
        onClick={() => {
          const element = audio.current
          if (!element) return
          element.paused ? void element.play() : element.pause()
        }}
        className={clsx(
          'grid shrink-0 place-items-center rounded-full bg-accent-500 text-white transition-transform active:scale-95',
          compact ? 'size-8' : 'size-11',
        )}
        aria-label={playing ? 'Pause' : 'Play'}
      >
        {playing ? (
          <svg viewBox="0 0 24 24" className={compact ? 'size-3.5' : 'size-5'} fill="currentColor">
            <rect x="6" y="5" width="4" height="14" rx="1" />
            <rect x="14" y="5" width="4" height="14" rx="1" />
          </svg>
        ) : (
          <svg viewBox="0 0 24 24" className={compact ? 'size-3.5' : 'size-5'} fill="currentColor">
            <path d="M8 5.5v13l11-6.5z" />
          </svg>
        )}
      </button>

      <div className="min-w-0 flex-1">
        <Waveform
          peaks={peaks}
          progress={progress}
          height={compact ? 28 : 48}
          window={marker}
          onSeek={(fraction) => {
            const element = audio.current
            if (element?.duration) element.currentTime = fraction * element.duration
          }}
        />
        {showWindow && !compact && (
          <div className="mt-1 flex items-center gap-2 text-[11px] text-muted">
            <span className={clip.window_source === 'energy' ? 'text-amber-500' : ''}>
              {clip.window_source === 'energy'
                ? 'Could not find the wake word — using the loudest part'
                : `Trained on ${offset.toFixed(1)}–${(offset + WINDOW_SECONDS).toFixed(1)}s`}
            </span>
            <input
              type="range"
              min={0}
              max={Math.max(0, clipSeconds - WINDOW_SECONDS)}
              step={0.05}
              value={offset}
              onChange={(event) => setOffset(Number(event.target.value))}
              onMouseUp={() => void api.data.setWindow(clip.clip_id, offset)}
              onTouchEnd={() => void api.data.setWindow(clip.clip_id, offset)}
              className="h-1 flex-1 accent-[var(--color-accent-500)]"
              aria-label="Move the part of this clip used for training"
            />
          </div>
        )}
      </div>

      <audio
        ref={audio}
        src={api.data.audioUrl(clip.clip_id)}
        preload="none"
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => {
          setPlaying(false)
          setProgress(0)
        }}
        onTimeUpdate={(event) => {
          const element = event.currentTarget
          if (element.duration) setProgress(element.currentTime / element.duration)
        }}
      />
    </div>
  )
}
