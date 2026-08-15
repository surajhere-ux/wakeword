import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api, type ClipStats, type EpochMetric, type Job } from '@/lib/api'
import { clsx, duration } from '@/lib/format'
import { useAsync, useJobs } from '@/hooks/useLive'
import {
  Badge,
  Button,
  Callout,
  Card,
  ConfirmDialog,
  EmptyState,
  Input,
  ProgressBar,
  Spinner,
  StatTile,
  useToast,
} from '@/components/ui'

export function TrainPage({ jobs }: { jobs: ReturnType<typeof useJobs> }) {
  const { notify } = useToast()
  const environment = useAsync(() => api.train.environment())
  const noise = useAsync(() => api.train.noise())
  const dataset = useAsync(() => api.train.datasetInfo())
  const stats = useAsync(() => api.data.stats())
  const [confirm, setConfirm] = useState<null | 'synthesize'>(null)
  const [runName, setRunName] = useState('')

  const active = jobs.active
  const lastTrain = jobs.jobs.find((job) => job.type === 'train')

  // Refresh the summaries whenever a job finishes.
  const previousActive = useRef<string | null>(null)
  useEffect(() => {
    if (previousActive.current && !active) {
      noise.reload()
      dataset.reload()
      stats.reload()
    }
    previousActive.current = active?.id ?? null
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active?.id])

  const submit = async (type: string, params?: Record<string, unknown>) => {
    try {
      await api.train.submit(type, params)
      notify('Started — you can leave this page, it keeps running')
    } catch (error) {
      notify((error as Error).message, 'error')
    }
  }

  const readiness = useReadiness(stats.data, noise.data, dataset.data)

  return (
    <div className="space-y-4">
      {active && <ActiveJobCard job={active} onCancel={() => api.train.cancel(active.id)} />}

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_300px]">
        <div className="space-y-4">
          <Card
            title="Steps"
            subtitle="Run these in order. Each one is safe to repeat."
            padded={false}
          >
            <ol className="divide-y divide-[var(--border-subtle)]">
              <StepRow
                number={1}
                title="Build the dataset"
                description="Turns your recordings and the synthetic speech into training features, mixing real background noise underneath."
                busy={active?.type === 'dataset'}
                disabled={!!active}
                action="Build"
                onRun={() => submit('dataset')}
                status={
                  dataset.data?.exists
                    ? `ready · ${(dataset.data as any)?.splits?.train?.total ?? '?'} training samples`
                    : 'not built yet'
                }
                ready={!!dataset.data?.exists}
              />
              <StepRow
                number={2}
                title="Train the model"
                description="Trains, evaluates on held-out data, exports to ONNX, and saves it as a new version you can roll back to."
                busy={active?.type === 'train'}
                disabled={!!active || !dataset.data?.exists}
                action="Train"
                onRun={() => {
                  void submit('train', { name: runName.trim() || undefined })
                  setRunName('')
                }}
                extra={
                  <Input
                    value={runName}
                    maxLength={60}
                    placeholder="Name this model (optional) — e.g. with-music-v2"
                    onChange={(event) => setRunName(event.target.value)}
                    className="mt-2 text-xs"
                  />
                }
                status={
                  environment.data?.cuda_available
                    ? `on ${environment.data.gpu_name ?? 'GPU'}`
                    : 'on CPU — this will be slow'
                }
                ready={!!lastTrain && lastTrain.status === 'succeeded'}
              />
              <StepRow
                number={3}
                title="Check it in the real world"
                description="Replays your background and wake-word clips through the real detector to measure false triggers per hour."
                busy={active?.type === 'evaluate'}
                disabled={!!active}
                action="Measure"
                onRun={() => submit('evaluate')}
                status="results appear on the Models page"
                ready={false}
              />
            </ol>
          </Card>

          {lastTrain && <TrainingChart job={lastTrain} />}

          <Card
            title="Regenerate synthetic speech"
            subtitle="Only needed after changing the wake word — it takes a while"
            action={
              <Button
                size="sm"
                variant="secondary"
                disabled={!!active}
                onClick={() => setConfirm('synthesize')}
              >
                Regenerate
              </Button>
            }
          >
            <p className="text-xs leading-relaxed text-secondary">
              Synthesises the wake word and confusable words across dozens of text-to-speech
              voices, then rebuilds the dataset. This needs an internet connection and can take
              20–40 minutes.
            </p>
          </Card>

          <JobHistory jobs={jobs.jobs} />
        </div>

        <div className="space-y-4">
          <Card title="Ready to train?">
            <ul className="space-y-2.5">
              {readiness.map((check) => (
                <li key={check.label} className="flex gap-2.5">
                  <span
                    className={clsx(
                      'mt-0.5 grid size-4 shrink-0 place-items-center rounded-full text-[10px] font-bold text-white',
                      check.ok ? 'bg-emerald-500' : check.warn ? 'bg-amber-500' : 'bg-rose-500',
                    )}
                  >
                    {check.ok ? '✓' : '!'}
                  </span>
                  <div className="min-w-0">
                    <div className="text-xs font-medium">{check.label}</div>
                    <div className="text-[11px] leading-relaxed text-muted">{check.detail}</div>
                  </div>
                </li>
              ))}
            </ul>
          </Card>

          <Card title="Background noise" subtitle="What makes music survivable">
            {noise.data ? (
              <>
                <div className="grid grid-cols-2 gap-2">
                  <StatTile label="Noise files" value={noise.data.files} />
                  <StatTile label="Duration" value={duration(noise.data.total_duration_s)} />
                </div>
                {noise.data.files === 0 ? (
                  <Callout tone="warn" title="No background audio yet">
                    Without real music and room noise the model has never heard any, which is
                    exactly why it broke. Record a “Music &amp; TV” session, or label some clips
                    as background.
                  </Callout>
                ) : (
                  <p className="mt-2.5 text-[11px] leading-relaxed text-muted">
                    Built from your clips labelled <em>background</em>. This audio is mixed
                    underneath the wake word during training and also used as negative examples on
                    its own.
                  </p>
                )}
              </>
            ) : (
              <Spinner className="size-4 text-muted" />
            )}
          </Card>

          <Card title="Hardware">
            {environment.data ? (
              <dl className="space-y-1.5 text-xs">
                <Row label="Training on" value={environment.data.device.toUpperCase()} />
                {environment.data.gpu_name && (
                  <Row label="GPU" value={environment.data.gpu_name.replace('NVIDIA GeForce ', '')} />
                )}
                {environment.data.gpu_memory_gb && (
                  <Row label="GPU memory" value={`${environment.data.gpu_memory_gb} GB`} />
                )}
                <Row
                  label="Mixed precision"
                  value={environment.data.amp_enabled ? 'on' : 'off'}
                />
                <Row label="PyTorch" value={environment.data.torch_version} />
              </dl>
            ) : (
              <Spinner className="size-4 text-muted" />
            )}
            <p className="mt-2.5 text-[11px] leading-relaxed text-muted">
              Training uses the GPU. Detection deliberately stays on one CPU thread — the model is
              tiny, and a GPU would keep itself awake for no gain.
            </p>
          </Card>
        </div>
      </div>

      <ConfirmDialog
        open={confirm === 'synthesize'}
        title="Regenerate synthetic speech?"
        message="This downloads speech from dozens of voices and rebuilds the whole dataset. It needs internet and can take 20–40 minutes. Your recorded clips are not touched."
        confirmLabel="Start"
        onCancel={() => setConfirm(null)}
        onConfirm={() => {
          setConfirm(null)
          void submit('synthesize')
        }}
      />
    </div>
  )
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-3">
      <dt className="text-muted">{label}</dt>
      <dd className="truncate font-medium">{value}</dd>
    </div>
  )
}

function StepRow({
  number,
  title,
  description,
  action,
  status,
  busy,
  disabled,
  ready,
  onRun,
  extra,
}: {
  number: number
  title: string
  description: string
  action: string
  status: string
  busy?: boolean
  disabled?: boolean
  ready?: boolean
  onRun: () => void
  /** Rendered under the status line — a per-step input, for example. */
  extra?: ReactNode
}) {
  return (
    <li className="flex gap-3 px-4 py-4 sm:px-5">
      <span
        className={clsx(
          'grid size-6 shrink-0 place-items-center rounded-full text-xs font-semibold',
          ready ? 'bg-emerald-500 text-white' : 'surface-sunken text-muted',
        )}
      >
        {ready ? '✓' : number}
      </span>
      <div className="min-w-0 flex-1">
        <h3 className="text-sm font-semibold">{title}</h3>
        <p className="mt-0.5 text-xs leading-relaxed text-secondary">{description}</p>
        <p className="mt-1 text-[11px] text-muted">{status}</p>
        {extra}
      </div>
      <Button
        size="sm"
        variant={ready ? 'secondary' : 'primary'}
        loading={busy}
        disabled={disabled}
        onClick={onRun}
        className="self-center"
      >
        {action}
      </Button>
    </li>
  )
}

function ActiveJobCard({ job, onCancel }: { job: Job; onCancel: () => void }) {
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight })
  }, [job.logs?.length])

  return (
    <Card
      title={job.title}
      subtitle={job.message}
      action={
        <Button size="sm" variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
      }
    >
      <div className="mb-2 flex items-center gap-3">
        <div className="flex-1">
          <ProgressBar value={job.progress} indeterminate={job.progress === 0} />
        </div>
        <span className="tabular w-12 text-right text-xs text-muted">
          {Math.round(job.progress * 100)}%
        </span>
        <span className="tabular w-14 text-right text-xs text-muted">
          {duration(job.elapsed)}
        </span>
      </div>

      {job.logs && job.logs.length > 0 && (
        <div
          ref={logRef}
          className="surface-sunken mt-3 max-h-40 overflow-y-auto rounded-lg p-2.5 font-mono text-[11px] leading-relaxed text-secondary"
        >
          {job.logs.slice(-40).map((line, index) => (
            <div key={index} className="whitespace-pre-wrap">
              {line}
            </div>
          ))}
        </div>
      )}
    </Card>
  )
}

function TrainingChart({ job }: { job: Job }) {
  const epochs = (job.metrics?.epochs ?? []) as EpochMetric[]

  if (!epochs.length) {
    return (
      <Card title="Training progress">
        <EmptyState
          title={job.status === 'running' ? 'Waiting for the first epoch' : 'No training data yet'}
          description="Loss and accuracy will appear here as it trains."
        />
      </Card>
    )
  }

  const best = epochs.reduce((a, b) => (b.val_loss < a.val_loss ? b : a))

  return (
    <Card
      title="Training progress"
      subtitle={`${epochs.length} epochs · best validation loss ${best.val_loss.toFixed(4)} at epoch ${best.epoch}`}
      action={
        <Badge
          className={
            job.status === 'succeeded'
              ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-500'
              : job.status === 'failed'
                ? 'border-rose-500/30 bg-rose-500/15 text-rose-500'
                : undefined
          }
        >
          {job.status}
        </Badge>
      }
    >
      <div className="grid gap-4 sm:grid-cols-2">
        <MetricChart epochs={epochs} keys={['loss', 'val_loss']} label="Loss (lower is better)" />
        <MetricChart epochs={epochs} keys={['auc', 'val_auc']} label="AUC (higher is better)" domain={[0.5, 1]} />
      </div>
    </Card>
  )
}

function MetricChart({
  epochs,
  keys,
  label,
  domain,
}: {
  epochs: EpochMetric[]
  keys: (keyof EpochMetric)[]
  label: string
  domain?: [number, number]
}) {
  const colors = ['var(--color-accent-500)', '#38bdf8']
  return (
    <div>
      <p className="mb-1.5 text-[11px] font-medium text-muted">{label}</p>
      <ResponsiveContainer width="100%" height={160}>
        <LineChart data={epochs} margin={{ top: 4, right: 6, bottom: 0, left: -18 }}>
          <CartesianGrid stroke="var(--border-subtle)" vertical={false} />
          <XAxis
            dataKey="epoch"
            stroke="var(--text-muted)"
            fontSize={10}
            tickLine={false}
            axisLine={false}
          />
          <YAxis
            stroke="var(--text-muted)"
            fontSize={10}
            tickLine={false}
            axisLine={false}
            domain={domain ?? ['auto', 'auto']}
            tickFormatter={(value: number) => value.toFixed(2)}
          />
          <Tooltip
            contentStyle={{
              background: 'var(--surface-raised)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 10,
              fontSize: 11,
            }}
          />
          {keys.map((key, index) => (
            <Line
              key={String(key)}
              type="monotone"
              dataKey={String(key)}
              stroke={colors[index]}
              strokeWidth={2}
              dot={false}
              strokeDasharray={index === 1 ? '4 3' : undefined}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

function JobHistory({ jobs }: { jobs: Job[] }) {
  const finished = jobs.filter((job) => job.status !== 'running' && job.status !== 'queued')
  if (!finished.length) return null

  const tone = {
    succeeded: 'border-emerald-500/30 bg-emerald-500/15 text-emerald-500',
    failed: 'border-rose-500/30 bg-rose-500/15 text-rose-500',
    cancelled: 'border-ink-500/30 bg-ink-500/15 text-ink-500',
  } as Record<string, string>

  return (
    <Card title="Recent runs" padded={false}>
      <ul className="divide-y divide-[var(--border-subtle)]">
        {finished.slice(0, 8).map((job) => (
          <li key={job.id} className="flex items-center gap-3 px-4 py-2.5 sm:px-5">
            <Badge className={tone[job.status]}>{job.status}</Badge>
            <span className="min-w-0 flex-1 truncate text-xs">{job.title}</span>
            {job.error && (
              <span className="hidden max-w-[40%] truncate text-[11px] text-rose-500 sm:inline">
                {job.error}
              </span>
            )}
            <span className="tabular shrink-0 text-[11px] text-muted">{duration(job.elapsed)}</span>
          </li>
        ))}
      </ul>
    </Card>
  )
}

interface Check {
  label: string
  detail: string
  ok: boolean
  warn?: boolean
}

function useReadiness(
  stats: ClipStats | null,
  noise: { files: number } | null,
  dataset: { exists: boolean } | null,
): Check[] {
  return useMemo(() => {
    const wake = stats?.by_label.wake_word ?? 0
    const ratio = stats?.neg_pos_ratio ?? 0
    const unreviewed = stats?.unreviewed ?? 0

    return [
      {
        label: `${wake} wake-word clips`,
        detail:
          wake >= 100
            ? 'Plenty to work with.'
            : wake >= 30
              ? 'Workable. More recordings, especially over music, will help.'
              : 'Too few. Record a Core set session.',
        ok: wake >= 100,
        warn: wake >= 30,
      },
      {
        label: `${ratio ? ratio.toFixed(1) : 0}:1 negatives to positives`,
        detail:
          ratio >= 2.5
            ? 'Good balance for an always-on detector.'
            : 'Needs more negatives, or it will trigger too easily.',
        ok: ratio >= 2.5,
        warn: ratio >= 1.5,
      },
      {
        label: `${noise?.files ?? 0} background files`,
        detail:
          (noise?.files ?? 0) > 0
            ? 'Real noise will be mixed into training.'
            : 'No real-world noise. This is the main cause of music breaking detection.',
        ok: (noise?.files ?? 0) >= 10,
        warn: (noise?.files ?? 0) > 0,
      },
      {
        label: unreviewed ? `${unreviewed} clips unreviewed` : 'All clips reviewed',
        detail: unreviewed
          ? 'Unreviewed clips are excluded from training. Review them first.'
          : 'Nothing waiting.',
        ok: unreviewed === 0,
        warn: unreviewed < 50,
      },
      {
        label: dataset?.exists ? 'Dataset built' : 'Dataset not built',
        detail: dataset?.exists
          ? 'Rebuild it after adding or relabelling clips.'
          : 'Run step 1 before training.',
        ok: !!dataset?.exists,
      },
    ]
  }, [stats, noise, dataset])
}
