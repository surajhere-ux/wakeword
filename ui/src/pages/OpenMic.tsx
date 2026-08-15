/**
 * Open-mic recording: leave the microphone running, judge the clips afterwards.
 *
 * Guided prompts are precise but slow, and they cannot capture the thing this
 * model most needs -- ten minutes of your actual room with the TV on. So this
 * mode records continuously and cuts the stream into fixed segments, each one a
 * reviewable clip in a named session.
 *
 * Segments are uploaded as they are cut rather than at the end. A ten-minute
 * session that ends with a closed laptop still keeps nine and a half minutes,
 * and memory use stays flat instead of growing with the recording.
 *
 * Nothing starts until Start is pressed.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type ClipLabel, type RecordingSession } from '@/lib/api'
import { clsx, duration, LABEL_STYLES } from '@/lib/format'
import { AudioRecorder, MicrophoneUnavailable, microphoneSupport } from '@/lib/recorder'
import { LevelMeter } from '@/components/viz'
import {
  Badge,
  Button,
  Callout,
  Card,
  Field,
  Input,
  Select,
  useToast,
} from '@/components/ui'

/**
 * Seconds per stored clip.
 *
 * The model only ever sees a 1.5 s window, so a long segment has to be
 * searched for the wake word before training. That works, but two things get
 * easier the shorter the segment is: the search is more reliable, and a
 * segment can only contribute one window, so two utterances in one segment
 * means one of them is wasted.
 *
 * Sessions where you are *saying* the wake word therefore cut short. Sessions
 * that are background throughout stay long, because every window of a negative
 * is used regardless of where the boundaries fall.
 */
const SEGMENT_SECONDS = { positive: 3, negative: 6 }

/**
 * Overlap carried between segments, in seconds.
 *
 * Without it, a wake word spoken across a cut is chopped in half and lost from
 * both segments. Cheap insurance: overlapping audio is not duplicate audio, so
 * nothing is rejected by the content hash.
 */
const SEGMENT_OVERLAP_S = 1.0

interface Preset {
  id: string
  name: string
  description: string
  /** Applied to every clip in the session when it ends, unless changed. */
  suggested: ClipLabel
  tags: string[]
  instruction: string
  /** Whether you will be saying the wake word during this session. */
  expectsWakeWord?: boolean
}

const PRESETS: Preset[] = [
  {
    id: 'music',
    name: 'Music & TV',
    description: 'The single most valuable recording you can make.',
    suggested: 'background',
    tags: ['music'],
    instruction:
      'Play music or leave the TV on and say nothing. Every second of this teaches the ' +
      'model what to ignore. Ten minutes is plenty.',
  },
  {
    id: 'wake_over_noise',
    name: 'Wake word over noise',
    description: 'Say it while something else is playing.',
    suggested: 'wake_word',
    expectsWakeWord: true,
    tags: ['music', 'noisy'],
    instruction:
      'Keep the music on and say the wake word every few seconds, at different distances ' +
      'and volumes. Review afterwards and mark the segments that actually contain it.',
  },
  {
    id: 'room',
    name: 'Just the room',
    description: 'Ambience: fan, fridge, traffic, keyboard.',
    suggested: 'background',
    tags: ['silence'],
    instruction: 'Leave it running and go about your business. Do not speak.',
  },
  {
    id: 'talking',
    name: 'Normal conversation',
    description: 'Speech that is not the wake word.',
    suggested: 'hard_negative',
    tags: ['other_speech'],
    instruction:
      'Talk normally, or leave a podcast playing. Avoid saying the wake word — this ' +
      'session teaches the model what everyday speech sounds like.',
  },
  {
    id: 'freeform',
    name: 'Anything',
    description: 'Record now, decide later.',
    suggested: 'unreviewed',
    tags: [],
    instruction: 'Everything is saved unreviewed for you to sort out on the Review page.',
    expectsWakeWord: true,
  },
]

type State = 'idle' | 'recording' | 'stopping'

export function OpenMicSession({
  contributor,
  collectorMode = false,
  onExit,
}: {
  contributor: string
  collectorMode?: boolean
  onExit: () => void
}) {
  const { notify } = useToast()
  const recorder = useRef<AudioRecorder>(new AudioRecorder())
  const timer = useRef<number>()
  const uploading = useRef(0)

  const [preset, setPreset] = useState<Preset>(PRESETS[0])
  const [name, setName] = useState('')
  const [state, setState] = useState<State>('idle')
  const [session, setSession] = useState<RecordingSession | null>(null)
  const [elapsed, setElapsed] = useState(0)
  const [segments, setSegments] = useState(0)
  const [level, setLevel] = useState(-100)
  const [error, setError] = useState<string | null>(null)

  const support = microphoneSupport()

  useEffect(() => {
    const instance = recorder.current
    return () => {
      window.clearInterval(timer.current)
      instance.close()
    }
  }, [])

  // Level meter, only while the mic is actually open.
  useEffect(() => {
    if (state !== 'recording') return
    let frame = 0
    const tick = () => {
      frame = requestAnimationFrame(tick)
      setLevel(recorder.current.level().dbfs)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [state])

  const uploadSegment = useCallback(
    async (blob: Blob, sessionId: string) => {
      uploading.current += 1
      try {
        const form = new FormData()
        form.append('audio', blob, 'segment.wav')
        form.append('label', 'unreviewed')
        form.append('tags', preset.tags.join(','))
        form.append('candidate_type', 'continuous')
        form.append('session_id', sessionId)
        form.append('contributor', contributor)
        const result = await api.record.upload(form)
        // Digital silence hashes identically every time, so an unchanging
        // segment is rejected as a duplicate. That is the right outcome, and
        // not something to report as an error.
        if (!result.duplicate) setSegments((n) => n + 1)
      } catch (err) {
        notify((err as Error).message, 'error')
      } finally {
        uploading.current -= 1
      }
    },
    [contributor, notify, preset.tags],
  )

  const start = async () => {
    setError(null)
    try {
      await recorder.current.open()
    } catch (err) {
      setError(err instanceof MicrophoneUnavailable ? err.message : String(err))
      return
    }

    let created: RecordingSession
    try {
      created = await api.record.session({
        kind: 'continuous',
        name: name.trim() || `${preset.name} — ${new Date().toLocaleString()}`,
        contributor,
      })
    } catch (err) {
      setError((err as Error).message)
      return
    }

    setSession(created)
    setSegments(0)
    setElapsed(0)
    recorder.current.start()
    setState('recording')

    const segment = preset.expectsWakeWord
      ? SEGMENT_SECONDS.positive
      : SEGMENT_SECONDS.negative

    const startedAt = Date.now()
    timer.current = window.setInterval(() => {
      setElapsed((Date.now() - startedAt) / 1000)
      if (recorder.current.captured >= segment) {
        void uploadSegment(
          recorder.current.flush(SEGMENT_OVERLAP_S), created.session_id,
        )
      }
    }, 250)
  }

  const stop = async () => {
    setState('stopping')
    window.clearInterval(timer.current)

    const tail = recorder.current.stop()
    recorder.current.close()

    if (session) {
      // Anything shorter than a second is not worth reviewing.
      if (tail.size > 44 + 16000 * 2) await uploadSegment(tail, session.session_id)
      while (uploading.current > 0) await new Promise((r) => setTimeout(r, 120))

      try {
        const ended = await api.sessions.end(session.session_id)
        setSession(ended)
      } catch {
        /* the session still exists; ending it is a convenience */
      }
    }
    setState('idle')
  }

  const labelAll = async (label: ClipLabel) => {
    if (!session) return
    try {
      const result = await api.sessions.labelAll(session.session_id, label)
      setSession(result.session)
      notify(`${result.updated} clip${result.updated === 1 ? '' : 's'} marked as ${LABEL_STYLES[label].name.toLowerCase()}`, 'success')
    } catch (err) {
      notify((err as Error).message, 'error')
    }
  }

  const recorded = state === 'idle' && session && segments > 0

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <Button variant="ghost" size="sm" onClick={onExit} disabled={state === 'recording'}>
          ← Back
        </Button>
        <h2 className="flex-1 text-sm font-semibold">Open mic</h2>
        {state === 'recording' && (
          <Badge className="border-rose-500/30 bg-rose-500/15 text-rose-500">recording</Badge>
        )}
      </div>

      {!support.supported && (
        <Callout tone="warn" title="This browser will not open the microphone">
          {support.reason}
        </Callout>
      )}
      {error && (
        <Callout tone="danger" title="Could not start">
          {error}
        </Callout>
      )}

      <Card>
        <div className="flex flex-col items-center py-4 text-center">
          <div className="tabular text-5xl font-semibold tracking-tight">
            {formatClock(elapsed)}
          </div>
          <p className="mt-1 text-xs text-muted">
            {segments} clip{segments === 1 ? '' : 's'} saved · one every{' '}
            {preset.expectsWakeWord ? SEGMENT_SECONDS.positive : SEGMENT_SECONDS.negative}s
          </p>

          <div className="mt-6">
            {state === 'recording' ? (
              <button
                onClick={stop}
                className="grid size-28 place-items-center rounded-full bg-rose-500 text-white transition-transform active:scale-95"
                aria-label="Stop recording"
              >
                <span className="block size-9 rounded-lg bg-current" />
              </button>
            ) : state === 'stopping' ? (
              <div className="grid size-28 place-items-center text-sm text-muted">Saving…</div>
            ) : (
              <button
                onClick={start}
                disabled={!support.supported}
                className="grid size-28 place-items-center rounded-full bg-accent-500 text-white transition-transform active:scale-95 disabled:opacity-40"
                aria-label="Start recording"
              >
                <svg viewBox="0 0 24 24" className="size-10" fill="currentColor">
                  <circle cx="12" cy="12" r="8" />
                </svg>
              </button>
            )}
          </div>

          {state === 'recording' && (
            <>
              <div className="mt-5 flex w-full max-w-xs items-center gap-2">
                <LevelMeter dbfs={level} />
                <span className="tabular w-12 text-right text-[11px] text-muted">
                  {level.toFixed(0)} dB
                </span>
              </div>
              <p className="mt-4 max-w-sm text-xs leading-relaxed text-secondary">
                {preset.instruction}
              </p>
            </>
          )}
        </div>
      </Card>

      {state === 'idle' && !recorded && (
        <Card title="What are you recording?">
          <div className="grid gap-2 sm:grid-cols-2">
            {PRESETS.map((option) => (
              <button
                key={option.id}
                onClick={() => setPreset(option)}
                className={clsx(
                  'rounded-xl border p-3 text-left transition-colors',
                  option.id === preset.id
                    ? 'border-accent-500 bg-accent-500/10'
                    : 'border-[var(--border-subtle)] hover:border-accent-500/40',
                )}
              >
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium">{option.name}</span>
                  {option.id === 'music' && (
                    <Badge className="border-accent-500/30 bg-accent-500/15 text-accent-600 dark:text-accent-400">
                      most useful
                    </Badge>
                  )}
                </div>
                <p className="mt-0.5 text-[11px] leading-relaxed text-muted">
                  {option.description}
                </p>
              </button>
            ))}
          </div>

          <div className="mt-3">
            <Field label="Name this session" hint="Optional — it just makes it easier to find later.">
              <Input
                value={name}
                placeholder={`${preset.name} — ${new Date().toLocaleDateString()}`}
                maxLength={80}
                onChange={(event) => setName(event.target.value)}
              />
            </Field>
          </div>

          <p className="mt-3 text-[11px] leading-relaxed text-muted">{preset.instruction}</p>
        </Card>
      )}

      {recorded && session && (
        <Card
          title="Now judge it"
          subtitle={`${session.name} · ${session.clip_count} clips · ${duration(session.duration_s)}`}
        >
          <p className="text-xs leading-relaxed text-secondary">
            If the whole session was one kind of sound, label it all at once. Otherwise open it
            on the {collectorMode ? 'Check' : 'Review data'} page and go through it clip by clip
            — the keyboard shortcuts make that quick.
          </p>

          <div className="mt-3 flex flex-wrap gap-2">
            {(['background', 'hard_negative', 'wake_word', 'ignore'] as ClipLabel[]).map((label) => (
              <Button
                key={label}
                size="sm"
                variant={label === preset.suggested ? 'primary' : 'secondary'}
                onClick={() => labelAll(label)}
              >
                All of it is {LABEL_STYLES[label].name.toLowerCase()}
              </Button>
            ))}
          </div>

          <div className="mt-3 flex flex-wrap gap-2">
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                setSession(null)
                setSegments(0)
                setElapsed(0)
              }}
            >
              Record another
            </Button>
            {!collectorMode && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  window.location.hash = `#/data?session=${session.session_id}`
                }}
              >
                Review these clips
              </Button>
            )}
          </div>
        </Card>
      )}
    </div>
  )
}

function formatClock(seconds: number): string {
  const total = Math.floor(seconds)
  const minutes = Math.floor(total / 60)
  return `${String(minutes).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`
}

// ---------------------------------------------------------------------------
// Session list
// ---------------------------------------------------------------------------

export function SessionList({
  onOpen,
  compact = false,
}: {
  onOpen?: (session: RecordingSession) => void
  compact?: boolean
}) {
  const { notify } = useToast()
  const [sessions, setSessions] = useState<RecordingSession[]>([])
  const [busy, setBusy] = useState(false)

  const load = useCallback(() => {
    api.sessions
      .list()
      .then((result) => setSessions(result.sessions))
      .catch(() => undefined)
  }, [])

  useEffect(load, [load])

  if (!sessions.length) {
    return (
      <p className="px-1 text-xs text-muted">
        No recording sessions yet. Anything you record is grouped into one so you can review it
        together later.
      </p>
    )
  }

  return (
    <div className="space-y-2">
      {sessions.slice(0, compact ? 5 : 50).map((session) => (
        <div key={session.session_id} className="surface flex flex-wrap items-center gap-3 p-3">
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2">
              <span className="truncate text-sm font-medium">{session.name}</span>
              {session.open && (
                <Badge className="border-emerald-500/30 bg-emerald-500/15 text-emerald-500">
                  open
                </Badge>
              )}
            </div>
            <p className="mt-0.5 text-[11px] text-muted">
              {session.kind.replace('_', ' ')} · {session.clip_count} clips ·{' '}
              {duration(session.duration_s)}
              {session.contributor !== 'me' ? ` · ${session.contributor}` : ''}
            </p>
          </div>

          {session.unreviewed > 0 && (
            <Badge className="border-amber-500/30 bg-amber-500/15 text-amber-600 dark:text-amber-400">
              {session.unreviewed} to review
            </Badge>
          )}

          <div className="flex gap-2">
            {session.unreviewed > 0 && (
              <Select
                value=""
                disabled={busy}
                onChange={async (event) => {
                  const label = event.target.value as ClipLabel
                  if (!label) return
                  setBusy(true)
                  try {
                    const result = await api.sessions.labelAll(session.session_id, label)
                    notify(`${result.updated} clips labelled`, 'success')
                    load()
                  } catch (error) {
                    notify((error as Error).message, 'error')
                  } finally {
                    setBusy(false)
                  }
                }}
                className="w-40 text-xs"
              >
                <option value="">Label all as…</option>
                <option value="background">Background / music</option>
                <option value="hard_negative">Not the wake word</option>
                <option value="wake_word">Wake word</option>
                <option value="ignore">Unusable</option>
              </Select>
            )}
            <Button
              size="sm"
              variant="ghost"
              onClick={() =>
                onOpen
                  ? onOpen(session)
                  : (window.location.hash = `#/data?session=${session.session_id}`)
              }
            >
              Open
            </Button>
          </div>
        </div>
      ))}
    </div>
  )
}
