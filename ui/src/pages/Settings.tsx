import { useEffect, useState } from 'react'
import { api } from '@/lib/api'
import { clsx } from '@/lib/format'
import { useAsync } from '@/hooks/useLive'
import {
  Badge,
  Button,
  Callout,
  Card,
  ConfirmDialog,
  Field,
  Input,
  Modal,
  SegmentedControl,
  Select,
  Slider,
  Spinner,
  Toggle,
  useToast,
} from '@/components/ui'

type Theme = 'light' | 'dark' | 'system'

/**
 * The GPU story, told honestly.
 *
 * Training and detection use completely separate stacks: PyTorch for one, ONNX
 * Runtime for the other. PyTorch can be running happily on CUDA while ONNX
 * Runtime silently falls back to the processor because its provider DLL could
 * not find a matching CUDA runtime. "GPU is not available" is the wrong thing
 * to say in that state, and it is the state this machine was in.
 */
function GpuStatus({ provider }: { provider: string }) {
  const { notify } = useToast()
  const report = useAsync(() => api.settings.gpu())
  const [repairing, setRepairing] = useState(false)

  const data = report.data
  if (report.loading || !data) return null

  const fix = data.cuda?.fix
  const wantsGpu = provider !== 'cpu'

  return (
    <div className="mt-3 space-y-2">
      <div className="surface-sunken rounded-xl p-3">
        <div className="flex flex-wrap gap-x-6 gap-y-1.5 text-xs">
          <StatusLine
            label="Training"
            ok={data.training_uses_gpu}
            value={
              data.training_uses_gpu
                ? (data.torch?.device ?? 'GPU')
                : 'processor'
            }
          />
          <StatusLine
            label="Detection"
            ok={data.inference_gpu_usable}
            value={data.inference_gpu_usable ? 'GPU available' : 'processor'}
            neutral={!wantsGpu}
          />
        </div>
        {data.advice && (
          <p className="mt-2 text-[11px] leading-relaxed text-secondary">{data.advice}</p>
        )}
      </div>

      {wantsGpu && !data.inference_gpu_usable && (
        <Callout
          tone={fix ? 'warn' : 'info'}
          title="Detection is running on the processor"
          action={
            fix ? (
              <Button
                size="sm"
                variant="secondary"
                loading={repairing}
                onClick={async () => {
                  setRepairing(true)
                  try {
                    await api.settings.repairGpu()
                    notify(
                      'Downloading the matching GPU runtime — watch the Train page for progress, then restart Pepper.',
                      'info',
                    )
                  } catch (error) {
                    notify((error as Error).message, 'error')
                  } finally {
                    setRepairing(false)
                  }
                }}
              >
                Fix it ({fix.download_mb} MB)
              </Button>
            ) : undefined
          }
        >
          {data.cuda?.reason}
          {fix && <div className="mt-1.5 text-[11px] opacity-90">{fix.summary}</div>}
        </Callout>
      )}

      <p className="text-[11px] leading-relaxed text-muted">
        onnxruntime {data.onnxruntime.version ?? '—'}
        {data.onnxruntime.expects_cuda_major
          ? ` (built for CUDA ${data.onnxruntime.expects_cuda_major})`
          : ''}
        {data.torch ? ` · torch ${data.torch.version}` : ''}
      </p>
    </div>
  )
}

function StatusLine({
  label,
  ok,
  value,
  neutral,
}: {
  label: string
  ok: boolean
  value: string
  neutral?: boolean
}) {
  return (
    <span className="flex items-center gap-1.5">
      <span
        className={clsx(
          'size-2 rounded-full',
          neutral ? 'bg-ink-400' : ok ? 'bg-emerald-500' : 'bg-amber-500',
        )}
      />
      <span className="text-muted">{label}</span>
      <span className="font-medium">{value}</span>
    </span>
  )
}

export function SettingsPage({ onWakeWordChanged }: { onWakeWordChanged: () => void }) {
  const { notify } = useToast()
  const settings = useAsync(() => api.settings.read())
  const diagnostics = useAsync(() => api.settings.diagnostics())

  const [theme, setTheme] = useState<Theme>(
    () => (localStorage.getItem('pepper.theme') as Theme) || 'system',
  )
  const [wakeWordOpen, setWakeWordOpen] = useState(false)
  const [resetTarget, setResetTarget] = useState<string | null>(null)

  useEffect(() => {
    const dark =
      theme === 'system'
        ? window.matchMedia('(prefers-color-scheme: dark)').matches
        : theme === 'dark'
    document.documentElement.classList.toggle('dark', dark)
    if (theme === 'system') localStorage.removeItem('pepper.theme')
    else localStorage.setItem('pepper.theme', theme)
  }, [theme])

  const config = settings.data?.config

  const update = async (patch: Record<string, unknown>, message = 'Saved') => {
    try {
      const result = await api.settings.patch(patch)
      notify(result.restart_required ? `${message} — restart to apply` : message, 'success')
      settings.reload()
    } catch (error) {
      notify((error as Error).message, 'error')
    }
  }

  if (!config) {
    return (
      <Card>
        <div className="flex justify-center py-16">
          <Spinner className="size-6 text-muted" />
        </div>
      </Card>
    )
  }

  return (
    <div className="space-y-4">
      <Card title="Wake word">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex-1">
            <p className="text-2xl font-semibold tracking-tight">“{config.wake_word.phrase}”</p>
            <p className="mt-0.5 text-xs text-muted">
              Changing this archives the current model and dataset, then you retrain.
            </p>
          </div>
          <Button variant="secondary" onClick={() => setWakeWordOpen(true)}>
            Change wake word
          </Button>
        </div>
      </Card>

      <Card title="Appearance">
        <SegmentedControl
          value={theme}
          onChange={setTheme}
          options={[
            { value: 'light', label: 'Light' },
            { value: 'dark', label: 'Dark' },
            { value: 'system', label: 'System' },
          ]}
        />
      </Card>

      <Card title="Detection" subtitle="These take effect immediately">
        <div className="space-y-5">
          <SliderRow
            label="Trigger threshold"
            value={config.wake_word.sensitivity}
            min={0.1}
            max={0.95}
            hint="How confident the model must be before it fires."
            onCommit={(value) => update({ wake_word: { sensitivity: value } })}
          />
          <SliderRow
            label="Release threshold"
            value={config.wake_word.release_threshold}
            min={0.05}
            max={0.6}
            hint="The score must fall below this before it can fire again. Prevents one word triggering twice."
            onCommit={(value) => update({ wake_word: { release_threshold: value } })}
          />
          <SliderRow
            label="Refractory period"
            value={config.wake_word.refractory_period}
            min={0.2}
            max={5}
            step={0.1}
            unit="s"
            hint="Minimum gap between two separate detections."
            onCommit={(value) => update({ wake_word: { refractory_period: value } })}
          />
          <Field label="Frames required" hint="Consecutive frames above the threshold before firing. Higher rejects brief noises but adds latency.">
            <Select
              value={String(config.wake_word.consecutive_hits)}
              onChange={(event) =>
                update({ wake_word: { consecutive_hits: Number(event.target.value) } })
              }
            >
              {[1, 2, 3, 4, 5].map((n) => (
                <option key={n} value={n}>
                  {n} frame{n > 1 ? 's' : ''} ({(n * 80).toFixed(0)}ms)
                </option>
              ))}
            </Select>
          </Field>
        </div>
      </Card>

      <Card title="Silence gate" subtitle="Skips the model when the room is quiet">
        <Toggle
          label="Enabled"
          description="Saves CPU and stops noise-driven false triggers. Leave this on."
          checked={config.vad.enabled}
          onChange={(value) => update({ vad: { enabled: value } })}
        />
        <div className="mt-3">
          <SliderRow
            label="Silence level"
            value={config.vad.min_rms_dbfs}
            min={-75}
            max={-25}
            step={1}
            unit=" dBFS"
            hint="Audio quieter than this is ignored entirely. Lower it if the detector misses quiet speech."
            onCommit={(value) => update({ vad: { min_rms_dbfs: value } })}
          />
        </div>
      </Card>

      <Card title="Noise handling">
        <Toggle
          label="Raise the threshold in noisy rooms"
          description="Automatically becomes stricter when the background is loud. Reduces false triggers while music plays, at the cost of needing a slightly clearer wake word."
          checked={config.runtime.adaptive_threshold.enabled}
          onChange={(value) =>
            update({ runtime: { adaptive_threshold: { enabled: value } } })
          }
        />
        <Toggle
          label="Collect clips while listening"
          description="Saves triggers, near misses and occasional background audio for review."
          checked={config.runtime.capture.enabled}
          onChange={(value) => update({ runtime: { capture: { enabled: value } } })}
        />
        <div className="mt-2">
          <SliderRow
            label="Clip limit"
            value={config.runtime.capture.max_clips_per_minute}
            min={0}
            max={30}
            step={1}
            unit="/min"
            hint="Caps how many clips get saved. Without a limit, music can generate one every few seconds."
            onCommit={(value) =>
              update({ runtime: { capture: { max_clips_per_minute: value } } })
            }
          />
        </div>
      </Card>

      <Card title="Performance">
        <Field
          label="Inference device"
          hint="CPU is the right choice here. The model is small enough that a GPU is no faster, and it keeps the GPU awake to do nothing."
        >
          <Select
            value={config.runtime.provider}
            onChange={(event) => update({ runtime: { provider: event.target.value } })}
          >
            <option value="cpu">CPU (recommended)</option>
            <option value="cuda">CUDA</option>
            <option value="directml">DirectML</option>
            <option value="auto">Automatic</option>
          </Select>
        </Field>

        <GpuStatus provider={config.runtime.provider} />

        <div className="mt-3">
          <Toggle
            label="Deploy mode"
            description="No telemetry, no clip collection, single-threaded. This is the state to leave it in once the model is good."
            checked={config.runtime.deploy_mode}
            onChange={(value) => update({ runtime: { deploy_mode: value } })}
          />
        </div>
      </Card>

      <Card title="Webhook" subtitle="Optional — call something when the wake word fires">
        <Field
          label="URL"
          hint="A JSON POST is sent on every detection. Leave blank to disable."
        >
          <Input
            defaultValue={config.runtime.webhook_url ?? ''}
            placeholder="http://localhost:5000/wake"
            onBlur={(event) =>
              update({ runtime: { webhook_url: event.target.value || null } }, 'Webhook saved')
            }
          />
        </Field>
      </Card>

      <Diagnostics data={diagnostics.data} loading={diagnostics.loading} />

      <Card title="Reset">
        <div className="space-y-2">
          <ResetRow
            title="Detection counters"
            description="Clears the session's detection and false-trigger counts."
            onClick={() => setResetTarget('detection_stats')}
          />
          <ResetRow
            title="Built dataset"
            description="Deletes the processed training arrays. Your recordings are untouched — rebuild them any time."
            onClick={() => setResetTarget('dataset')}
          />
          <ResetRow
            title="All review decisions"
            description="Marks every clip unreviewed again. The audio is kept, but you would have to relabel everything."
            danger
            onClick={() => setResetTarget('labels')}
          />
        </div>
      </Card>

      <p className="px-1 text-center text-[11px] text-muted">
        Configuration file: {settings.data?.config_path}
      </p>

      <WakeWordDialog
        open={wakeWordOpen}
        current={config.wake_word.phrase}
        onClose={() => setWakeWordOpen(false)}
        onChanged={() => {
          setWakeWordOpen(false)
          settings.reload()
          onWakeWordChanged()
        }}
      />

      <ConfirmDialog
        open={!!resetTarget}
        title="Are you sure?"
        message={
          resetTarget === 'labels'
            ? 'Every clip goes back to unreviewed. You would have to label all of them again — this cannot be undone.'
            : 'This can be redone at any time.'
        }
        danger={resetTarget === 'labels'}
        confirmLabel="Reset"
        onCancel={() => setResetTarget(null)}
        onConfirm={async () => {
          const target = resetTarget!
          setResetTarget(null)
          try {
            await api.settings.reset(target, true)
            notify('Reset done')
          } catch (error) {
            notify((error as Error).message, 'error')
          }
        }}
      />
    </div>
  )
}

function SliderRow({
  label,
  value,
  min,
  max,
  step = 0.01,
  unit = '',
  hint,
  onCommit,
}: {
  label: string
  value: number
  min: number
  max: number
  step?: number
  unit?: string
  hint?: string
  onCommit: (value: number) => void
}) {
  const [local, setLocal] = useState(value)
  useEffect(() => setLocal(value), [value])

  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between">
        <span className="text-xs font-medium">{label}</span>
        <span className="tabular text-xs text-muted">
          {step >= 1 ? local.toFixed(0) : local.toFixed(2)}
          {unit}
        </span>
      </div>
      <Slider value={local} min={min} max={max} step={step} onChange={setLocal} onCommit={onCommit} />
      {hint && <p className="mt-1 text-[11px] leading-relaxed text-muted">{hint}</p>}
    </div>
  )
}

function ResetRow({
  title,
  description,
  danger,
  onClick,
}: {
  title: string
  description: string
  danger?: boolean
  onClick: () => void
}) {
  return (
    <div className="flex items-center gap-3">
      <div className="min-w-0 flex-1">
        <p className="text-xs font-medium">{title}</p>
        <p className="text-[11px] leading-relaxed text-muted">{description}</p>
      </div>
      <Button size="sm" variant={danger ? 'danger' : 'secondary'} onClick={onClick}>
        Reset
      </Button>
    </div>
  )
}

function Diagnostics({ data, loading }: { data: Record<string, any> | null; loading: boolean }) {
  const [open, setOpen] = useState(false)

  return (
    <Card
      title="System"
      action={
        <Button size="sm" variant="ghost" onClick={() => setOpen((value) => !value)}>
          {open ? 'Hide' : 'Show'}
        </Button>
      }
    >
      {loading ? (
        <Spinner className="size-4 text-muted" />
      ) : !data ? null : (
        <>
          <div className="flex flex-wrap gap-1.5">
            <Badge>{data.platform}</Badge>
            <Badge>Python {data.python}</Badge>
            {data.torch && <Badge>PyTorch {data.torch}</Badge>}
            <Badge
              className={
                data.cuda_available
                  ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-500'
                  : undefined
              }
            >
              {data.cuda_available ? `GPU: ${data.gpu ?? 'yes'}` : 'No GPU'}
            </Badge>
            <Badge
              className={
                data.model_present
                  ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-500'
                  : 'border-rose-500/30 bg-rose-500/15 text-rose-500'
              }
            >
              {data.model_present ? 'Model loaded' : 'No model'}
            </Badge>
          </div>

          {open && (
            <pre className="surface-sunken mt-3 max-h-72 overflow-auto rounded-lg p-3 font-mono text-[11px] leading-relaxed">
              {JSON.stringify(data, null, 2)}
            </pre>
          )}
        </>
      )}
    </Card>
  )
}

function WakeWordDialog({
  open,
  current,
  onClose,
  onChanged,
}: {
  open: boolean
  current: string
  onClose: () => void
  onChanged: () => void
}) {
  const { notify } = useToast()
  const [phrase, setPhrase] = useState('')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<{ next_steps: string[]; note: string } | null>(null)

  const valid = /^[a-zA-Z ]{3,24}$/.test(phrase.trim()) && phrase.trim().toLowerCase() !== current

  if (result) {
    return (
      <Modal
        open
        onClose={onChanged}
        title="Wake word changed"
        footer={
          <Button variant="primary" onClick={onChanged}>
            Got it
          </Button>
        }
      >
        <div className="space-y-3 text-sm">
          <p className="text-secondary">{result.note}</p>
          <div>
            <p className="mb-1.5 text-xs font-semibold">What to do next</p>
            <ol className="space-y-1.5">
              {result.next_steps.map((step, index) => (
                <li key={index} className="flex gap-2 text-xs text-secondary">
                  <span className="surface-sunken grid size-5 shrink-0 place-items-center rounded-full text-[10px] font-semibold">
                    {index + 1}
                  </span>
                  {step}
                </li>
              ))}
            </ol>
          </div>
        </div>
      </Modal>
    )
  }

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="Change the wake word"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={!valid}
            loading={busy}
            onClick={async () => {
              setBusy(true)
              try {
                setResult(await api.settings.changeWakeWord(phrase.trim().toLowerCase()))
              } catch (error) {
                notify((error as Error).message, 'error')
              } finally {
                setBusy(false)
              }
            }}
          >
            Change it
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <Callout tone="warn" title="This starts over">
          The current model only knows “{current}”. It will be archived, not deleted, and you will
          need to generate speech and train again — roughly an hour of mostly unattended work.
        </Callout>

        <Field
          label="New wake word"
          hint="Two or three syllables works best. Avoid common words, and avoid anything that sounds like something you say often."
        >
          <Input
            value={phrase}
            autoFocus
            maxLength={24}
            placeholder="e.g. juniper"
            onChange={(event) => setPhrase(event.target.value)}
          />
        </Field>

        {phrase && !valid && (
          <p className="text-[11px] text-rose-500">
            {phrase.trim().toLowerCase() === current
              ? 'That is already the wake word.'
              : 'Use 3–24 letters and spaces only.'}
          </p>
        )}

        <p className="text-[11px] leading-relaxed text-muted">
          Your existing recordings of “{current}” are kept. Relabelling them as{' '}
          <em>not the wake word</em> afterwards is worth doing — it teaches the new model not to
          fire on the old one.
        </p>
      </div>
    </Modal>
  )
}
