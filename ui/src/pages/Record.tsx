import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type Prompt, type Template } from '@/lib/api'
import { clsx, LABEL_STYLES } from '@/lib/format'
import { AudioRecorder, MicrophoneUnavailable, microphoneSupport } from '@/lib/recorder'
import { OpenMicSession, SessionList } from '@/pages/OpenMic'
import { LevelMeter } from '@/components/viz'
import {
  Badge,
  Button,
  Callout,
  Card,
  EmptyState,
  Field,
  Input,
  ProgressBar,
  useToast,
} from '@/components/ui'

interface Step {
  prompt: Prompt
  index: number
  ofRepeat: number
}

/** Flatten a template's prompts into one take per repetition. */
function toSteps(template: Template): Step[] {
  const steps: Step[] = []
  template.prompts.forEach((prompt) => {
    for (let i = 0; i < prompt.repeat; i++) {
      steps.push({ prompt, index: i + 1, ofRepeat: prompt.repeat })
    }
  })
  return steps
}

export function RecordPage({ collectorMode = false }: { collectorMode?: boolean }) {
  const { notify } = useToast()
  const [templates, setTemplates] = useState<Template[]>([])
  const [wakeWord, setWakeWord] = useState('pepper')
  const [contributor, setContributor] = useState(
    () => localStorage.getItem('pepper.contributor') || '',
  )
  const [active, setActive] = useState<{ template: Template; steps: Step[] } | null>(null)
  const [openMic, setOpenMic] = useState(false)

  const support = microphoneSupport()

  useEffect(() => {
    api.record
      .templates()
      .then((result) => {
        setTemplates(result.templates)
        setWakeWord(result.wake_word)
        if (!contributor && result.contributor) setContributor(result.contributor)
      })
      .catch((error: Error) => notify(error.message, 'error'))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  if (openMic) {
    return (
      <OpenMicSession
        contributor={contributor || 'me'}
        collectorMode={collectorMode}
        onExit={() => setOpenMic(false)}
      />
    )
  }

  if (active) {
    return (
      <RecordingSession
        template={active.template}
        steps={active.steps}
        contributor={contributor || 'me'}
        collectorMode={collectorMode}
        onExit={() => setActive(null)}
      />
    )
  }

  return (
    <div className="space-y-4">
      {!support.supported && (
        <Callout tone="warn" title="Recording from this browser is blocked">
          {support.reason}
          <div className="mt-2 text-[11px] opacity-90">
            You can still record using the computer's own microphone below — the phone just acts
            as the remote control.
          </div>
        </Callout>
      )}

      <Card title="Who is recording?" subtitle="Every clip is tagged with this name">
        <Field
          label="Your name"
          hint="Used to group your clips and to name the file you send back."
        >
          <Input
            value={contributor}
            placeholder="e.g. Alex"
            maxLength={40}
            onChange={(event) => {
              setContributor(event.target.value)
              localStorage.setItem('pepper.contributor', event.target.value)
            }}
          />
        </Field>
      </Card>

      <button
        onClick={() => setOpenMic(true)}
        className="surface flex w-full items-center gap-4 p-4 text-left transition-colors hover:border-accent-500/50"
        style={{ boxShadow: 'var(--shadow-card)' }}
      >
        <span className="grid size-11 shrink-0 place-items-center rounded-full bg-accent-500 text-white">
          <svg viewBox="0 0 24 24" className="size-5" fill="currentColor">
            <circle cx="12" cy="12" r="8" />
          </svg>
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-2">
            <span className="text-sm font-semibold">Open mic</span>
            <Badge className="border-accent-500/30 bg-accent-500/15 text-accent-600 dark:text-accent-400">
              record now, sort later
            </Badge>
          </span>
          <span className="mt-0.5 block text-xs leading-relaxed text-secondary">
            Leave the microphone running and judge the clips afterwards. This is how you record
            ten minutes of music or a whole conversation without answering a question every six
            seconds.
          </span>
        </span>
      </button>

      <div>
        <h2 className="mb-2 px-1 text-sm font-semibold">Or work through prompts</h2>
        <div className="grid gap-3 sm:grid-cols-2">
          {templates.map((template) => {
            const steps = toSteps(template)
            const seconds = steps.reduce((sum, step) => sum + step.prompt.seconds + 1.2, 0)
            return (
              <button
                key={template.id}
                onClick={() => setActive({ template, steps })}
                className="surface group p-4 text-left transition-colors hover:border-accent-500/50"
                style={{ boxShadow: 'var(--shadow-card)' }}
              >
                <div className="mb-1 flex items-center gap-2">
                  <h3 className="text-sm font-semibold">{template.name}</h3>
                  {template.recommended && (
                    <Badge className="border-accent-500/30 bg-accent-500/15 text-accent-600 dark:text-accent-400">
                      start here
                    </Badge>
                  )}
                </div>
                <p className="text-xs leading-relaxed text-secondary">{template.description}</p>
                <div className="mt-3 flex items-center gap-3 text-[11px] text-muted">
                  <span>{steps.length} takes</span>
                  <span>·</span>
                  <span>about {Math.ceil(seconds / 60)} min</span>
                </div>
              </button>
            )
          })}
        </div>
      </div>

      <div>
        <h2 className="mb-2 px-1 text-sm font-semibold">Earlier sessions</h2>
        <SessionList compact />
      </div>

      <Callout tone="info" title={`Tips for recording “${wakeWord}”`}>
        <ul className="ml-4 list-disc space-y-1">
          <li>Say it the way you actually would — do not over-enunciate.</li>
          <li>Vary distance, volume and speed between takes. Variety beats volume.</li>
          <li>
            The music session matters most. Recording the wake word <em>over</em> music is what
            teaches the model to hear you through it.
          </li>
          <li>Record in the room you actually use it in.</li>
        </ul>
      </Callout>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

type Phase = 'ready' | 'countdown' | 'recording' | 'saving' | 'done'

function RecordingSession({
  template,
  steps,
  contributor,
  collectorMode,
  onExit,
}: {
  template: Template
  steps: Step[]
  contributor: string
  collectorMode: boolean
  onExit: () => void
}) {
  const { notify } = useToast()
  const recorder = useRef<AudioRecorder>(new AudioRecorder())
  const [sessionId, setSessionId] = useState(() => `rec_${Date.now()}`)
  const stopTimer = useRef<number>()

  const [cursor, setCursor] = useState(0)
  const [phase, setPhase] = useState<Phase>('ready')
  const [countdown, setCountdown] = useState(3)
  const [elapsed, setElapsed] = useState(0)
  const [level, setLevel] = useState(-100)
  const [saved, setSaved] = useState(0)
  const [micError, setMicError] = useState<string | null>(null)
  const [useServerMic, setUseServerMic] = useState(!microphoneSupport().supported)

  const step = steps[cursor]
  const finished = cursor >= steps.length

  // Level meter animation while the microphone is open.
  useEffect(() => {
    if (useServerMic) return
    let frame = 0
    const tick = () => {
      frame = requestAnimationFrame(tick)
      if (recorder.current.isRecording || phase === 'countdown') {
        setLevel(recorder.current.level().dbfs)
      }
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [phase, useServerMic])

  useEffect(() => {
    const instance = recorder.current
    return () => {
      window.clearTimeout(stopTimer.current)
      instance.close()
    }
  }, [])

  // Register the session up front so these takes are reviewable as a group,
  // and close it on the way out so it stops showing as still open.
  useEffect(() => {
    void api.record
      .session({
        session_id: sessionId,
        kind: 'guided',
        name: template.name,
        contributor,
        template_id: template.id,
      })
      .catch(() => undefined)
    return () => {
      void api.sessions.end(sessionId).catch(() => undefined)
    }
  }, [sessionId, template.id, template.name, contributor])

  const upload = useCallback(
    async (blob: Blob, prompt: Prompt) => {
      const form = new FormData()
      form.append('audio', blob, 'take.wav')
      form.append('label', prompt.label)
      form.append('tags', prompt.tags.join(','))
      form.append('prompt', prompt.text)
      form.append('session_id', sessionId)
      form.append('contributor', contributor)

      const result = await api.record.upload(form)
      if (result.duplicate) {
        notify('That take was identical to a previous one — skipped', 'info')
      } else {
        setSaved((count) => count + 1)
      }
    },
    [contributor, notify],
  )

  const finishTake = useCallback(async () => {
    setPhase('saving')
    try {
      const blob = recorder.current.stop()
      await upload(blob, step.prompt)
      setCursor((index) => index + 1)
      setPhase('ready')
    } catch (error) {
      notify((error as Error).message, 'error')
      setPhase('ready')
    }
  }, [step, upload, notify])

  const startTake = useCallback(async () => {
    setMicError(null)

    if (useServerMic) {
      setPhase('recording')
      try {
        const result = await api.record.serverMic({
          seconds: step.prompt.seconds,
          label: step.prompt.label,
          tags: step.prompt.tags,
          prompt: step.prompt.text,
          session_id: sessionId,
          contributor,
        })
        if (!result.duplicate) setSaved((count) => count + 1)
        setCursor((index) => index + 1)
      } catch (error) {
        notify((error as Error).message, 'error')
      }
      setPhase('ready')
      return
    }

    try {
      await recorder.current.open()
    } catch (error) {
      const message =
        error instanceof MicrophoneUnavailable ? error.message : String(error)
      setMicError(message)
      setPhase('ready')
      return
    }

    setPhase('countdown')
    for (let n = 3; n > 0; n--) {
      setCountdown(n)
      await new Promise((resolve) => window.setTimeout(resolve, 600))
    }

    recorder.current.start()
    setPhase('recording')
    setElapsed(0)

    const startedAt = Date.now()
    const interval = window.setInterval(() => setElapsed((Date.now() - startedAt) / 1000), 100)
    stopTimer.current = window.setTimeout(() => {
      window.clearInterval(interval)
      void finishTake()
    }, step.prompt.seconds * 1000)
  }, [step, useServerMic, contributor, finishTake, notify])

  const stopEarly = () => {
    window.clearTimeout(stopTimer.current)
    void finishTake()
  }

  const skip = () => {
    recorder.current.cancel()
    window.clearTimeout(stopTimer.current)
    setCursor((index) => index + 1)
    setPhase('ready')
  }

  if (finished) {
    return (
      <Card>
        <EmptyState
          icon="✓"
          title={`${template.name} complete`}
          description={
            <>
              {saved} clip{saved === 1 ? '' : 's'} saved.
              {collectorMode
                ? ' Go to Share to export them and send the file back.'
                : ' They are in Review data, ready to train on.'}
            </>
          }
          action={
            <div className="flex gap-2">
              <Button variant="secondary" onClick={onExit}>
                Back to sessions
              </Button>
              <Button
                variant="primary"
                onClick={() => {
                  setCursor(0)
                  setSaved(0)
                  setSessionId(`rec_${Date.now()}`)
                }}
              >
                Record it again
              </Button>
            </div>
          }
        />
      </Card>
    )
  }

  const style = LABEL_STYLES[step.prompt.label]
  const recordingProgress = phase === 'recording' ? elapsed / step.prompt.seconds : 0

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <Button variant="ghost" size="sm" onClick={onExit}>
          ← Exit
        </Button>
        <div className="flex-1">
          <ProgressBar value={cursor / steps.length} />
        </div>
        <span className="tabular text-xs text-muted">
          {cursor + 1}/{steps.length}
        </span>
      </div>

      {micError && (
        <Callout
          tone="danger"
          title="Microphone problem"
          action={
            <Button size="sm" variant="secondary" onClick={() => setUseServerMic(true)}>
              Use the computer's microphone instead
            </Button>
          }
        >
          {micError}
        </Callout>
      )}

      <Card>
        <div className="flex flex-col items-center py-6 text-center">
          <Badge className={style.chip}>{style.name}</Badge>

          <h2 className="mt-4 text-2xl leading-snug font-semibold tracking-tight sm:text-3xl">
            {step.prompt.text}
          </h2>

          {step.prompt.hint && (
            <p className="mt-2 max-w-sm text-xs leading-relaxed text-muted">{step.prompt.hint}</p>
          )}

          {step.ofRepeat > 1 && (
            <p className="mt-2 text-[11px] text-muted">
              take {step.index} of {step.ofRepeat}
            </p>
          )}

          <div className="mt-8 flex h-32 items-center justify-center">
            {phase === 'countdown' ? (
              <div className="text-6xl font-semibold text-accent-500 tabular-nums">{countdown}</div>
            ) : phase === 'recording' ? (
              <div className="relative">
                <div className="animate-pulse-ring absolute inset-0 rounded-full bg-accent-500" />
                <div className="relative grid size-28 place-items-center rounded-full bg-accent-500 text-white">
                  <span className="tabular text-2xl font-semibold">
                    {Math.max(0, step.prompt.seconds - elapsed).toFixed(1)}
                  </span>
                </div>
              </div>
            ) : phase === 'saving' ? (
              <div className="text-sm text-muted">Saving…</div>
            ) : (
              <button
                onClick={startTake}
                className="grid size-28 place-items-center rounded-full bg-accent-500 text-white transition-transform active:scale-95"
                aria-label="Start recording"
              >
                <svg viewBox="0 0 24 24" className="size-10" fill="currentColor">
                  <circle cx="12" cy="12" r="8" />
                </svg>
              </button>
            )}
          </div>

          {phase === 'recording' && (
            <div className="mt-4 w-full max-w-xs">
              <ProgressBar value={recordingProgress} />
            </div>
          )}

          {!useServerMic && (phase === 'recording' || phase === 'countdown') && (
            <div className="mt-4 flex w-full max-w-xs items-center gap-2">
              <LevelMeter dbfs={level} />
              <span className="tabular w-12 text-right text-[11px] text-muted">
                {level.toFixed(0)} dB
              </span>
            </div>
          )}

          <div className="mt-6 flex gap-2">
            {phase === 'recording' && step.prompt.seconds > 5 && (
              <Button variant="primary" onClick={stopEarly}>
                Stop now
              </Button>
            )}
            {phase === 'ready' && (
              <Button variant="ghost" size="sm" onClick={skip}>
                Skip this one
              </Button>
            )}
          </div>
        </div>
      </Card>

      <div className="flex items-center justify-between px-1 text-[11px] text-muted">
        <span>{saved} saved this session</span>
        <button
          className="underline underline-offset-2"
          onClick={() => setUseServerMic((value) => !value)}
        >
          {useServerMic ? 'Use this device’s microphone' : 'Use the computer’s microphone'}
        </button>
      </div>
    </div>
  )
}
