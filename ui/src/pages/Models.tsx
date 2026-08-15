import { useState } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api, type ModelVersion, type RealWorldEval } from '@/lib/api'
import { clsx, fileSize, percent, relativeTime } from '@/lib/format'
import { useAsync } from '@/hooks/useLive'
import {
  Badge,
  Button,
  Callout,
  Card,
  ConfirmDialog,
  EmptyState,
  Modal,
  Spinner,
  StatTile,
  useToast,
} from '@/components/ui'

export function ModelsPage() {
  const { notify } = useToast()
  const models = useAsync(() => api.models.list())
  const [detail, setDetail] = useState<ModelVersion | null>(null)
  const [confirmActivate, setConfirmActivate] = useState<ModelVersion | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<ModelVersion | null>(null)

  const versions = models.data?.versions ?? []
  const activeId = models.data?.active_id

  const activate = async (version: ModelVersion) => {
    try {
      await api.models.activate(version.id)
      notify(`${version.name} is now live`, 'success')
      models.reload()
    } catch (error) {
      notify((error as Error).message, 'error')
    }
  }

  if (models.loading) {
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
      {versions.length > 1 && (
        <Callout tone="info" title="Every training run is kept">
          If a new model turns out worse, activate the previous one and you are back to a working
          detector immediately. <strong>Download</strong> gives you a ZIP that runs anywhere —
          the model, the feature extraction it was trained with, and a working
          <code className="mx-1 rounded bg-[var(--surface-sunken)] px-1">detect.py</code>.
        </Callout>
      )}

      {!versions.length ? (
        <Card>
          <EmptyState
            title="No model versions yet"
            description="Train a model on the Train page. Each run is saved here so you can compare and roll back."
          />
        </Card>
      ) : (
        <div className="space-y-2">
          {versions.map((version) => (
            <ModelRow
              key={version.id}
              version={version}
              active={version.id === activeId}
              onActivate={() => setConfirmActivate(version)}
              onDetail={async () => setDetail(await api.models.get(version.id))}
              onDelete={() => setConfirmDelete(version)}
            />
          ))}
        </div>
      )}

      <Card title="How this model behaves in a real room" subtitle="Measured, not guessed">
        <p className="text-xs leading-relaxed text-secondary">
          Accuracy on a balanced test set says almost nothing about an always-on detector. What
          matters is how often it fires when you did not speak, over hours of real audio. Run{' '}
          <strong>Check it in the real world</strong> on the Train page to measure it, then apply
          the threshold it recommends.
        </p>
        {versions.find((v) => v.id === activeId)?.realworld && (
          <SweepChart evaluation={versions.find((v) => v.id === activeId)!.realworld!} />
        )}
      </Card>

      <ModelDetail model={detail} onClose={() => setDetail(null)} onApplied={models.reload} />

      <ConfirmDialog
        open={!!confirmActivate}
        title="Make this the live model?"
        message={
          <>
            The detector will switch to <strong>{confirmActivate?.name}</strong> immediately.
            Nothing is lost — you can switch back at any time.
          </>
        }
        confirmLabel="Activate"
        onCancel={() => setConfirmActivate(null)}
        onConfirm={() => {
          const version = confirmActivate!
          setConfirmActivate(null)
          void activate(version)
        }}
      />

      <ConfirmDialog
        open={!!confirmDelete}
        title="Delete this version?"
        message="The model file is removed permanently. Your recordings and dataset are untouched."
        confirmLabel="Delete"
        danger
        onCancel={() => setConfirmDelete(null)}
        onConfirm={async () => {
          const version = confirmDelete!
          setConfirmDelete(null)
          try {
            await api.models.remove(version.id)
            notify('Version deleted')
            models.reload()
          } catch (error) {
            notify((error as Error).message, 'error')
          }
        }}
      />
    </div>
  )
}

function ModelRow({
  version,
  active,
  onActivate,
  onDetail,
  onDelete,
}: {
  version: ModelVersion
  active: boolean
  onActivate: () => void
  onDetail: () => void
  onDelete: () => void
}) {
  const metrics = version.metrics as Record<string, number>

  return (
    <div
      className={clsx(
        'surface flex flex-wrap items-center gap-3 p-3.5',
        active && 'border-accent-500/60 ring-1 ring-accent-500/40',
      )}
    >
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="truncate text-sm font-semibold">{version.name}</h3>
          {active && (
            <Badge className="border-accent-500/30 bg-accent-500/15 text-accent-600 dark:text-accent-400">
              live
            </Badge>
          )}
          {!version.exists && (
            <Badge className="border-rose-500/30 bg-rose-500/15 text-rose-500">file missing</Badge>
          )}
        </div>
        <p className="mt-0.5 text-[11px] text-muted">
          {version.created_str} · {fileSize(version.size_kb / 1024)} · “{version.wake_word}”
        </p>
        {version.notes && <p className="mt-1 text-[11px] text-secondary">{version.notes}</p>}
      </div>

      <div className="flex gap-4 text-right">
        {metrics.auc != null && (
          <Metric label="AUC" value={metrics.auc.toFixed(4)} />
        )}
        {metrics.precision != null && (
          <Metric label="Precision" value={percent(metrics.precision, 1)} />
        )}
        {metrics.recall != null && <Metric label="Recall" value={percent(metrics.recall, 1)} />}
      </div>

      <div className="flex w-full gap-2 sm:w-auto">
        <Button size="sm" variant="ghost" onClick={onDetail} className="flex-1 sm:flex-none">
          Details
        </Button>
        {version.exists && (
          <a href={api.models.downloadUrl(version.id)} download className="flex-1 sm:flex-none">
            <Button size="sm" variant="secondary" className="w-full">
              Download
            </Button>
          </a>
        )}
        {!active && version.exists && (
          <Button size="sm" variant="primary" onClick={onActivate} className="flex-1 sm:flex-none">
            Use this
          </Button>
        )}
        {!active && (
          <Button size="sm" variant="ghost" onClick={onDelete}>
            Delete
          </Button>
        )}
      </div>
    </div>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-[10px] tracking-wide text-muted uppercase">{label}</div>
      <div className="tabular text-sm font-semibold">{value}</div>
    </div>
  )
}

function ModelDetail({
  model,
  onClose,
  onApplied,
}: {
  model: ModelVersion | null
  onClose: () => void
  onApplied: () => void
}) {
  const { notify } = useToast()
  if (!model) return null

  const metrics = model.metrics as Record<string, number | number[][]>
  const matrix = metrics.confusion_matrix as number[][] | undefined

  return (
    <Modal open onClose={onClose} title={model.name} wide>
      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <StatTile label="AUC" value={(metrics.auc as number)?.toFixed(4) ?? '—'} />
          <StatTile label="Precision" value={percent(metrics.precision as number, 1)} />
          <StatTile label="Recall" value={percent(metrics.recall as number, 1)} />
          <StatTile label="Threshold" value={(metrics.threshold as number)?.toFixed(3) ?? '—'} />
        </div>

        {matrix && (
          <Card title="Confusion matrix" subtitle="On the held-out test set">
            <table className="w-full text-center text-xs">
              <thead>
                <tr className="text-muted">
                  <th />
                  <th className="py-1 font-medium">said no</th>
                  <th className="py-1 font-medium">said yes</th>
                </tr>
              </thead>
              <tbody className="tabular">
                <tr>
                  <td className="py-1.5 text-right text-muted">actually no</td>
                  <td className="rounded-l-lg bg-emerald-500/10 py-1.5 font-semibold">{matrix[0][0]}</td>
                  <td className="rounded-r-lg bg-rose-500/10 py-1.5 font-semibold">{matrix[0][1]}</td>
                </tr>
                <tr>
                  <td className="py-1.5 text-right text-muted">actually yes</td>
                  <td className="rounded-l-lg bg-rose-500/10 py-1.5 font-semibold">{matrix[1][0]}</td>
                  <td className="rounded-r-lg bg-emerald-500/10 py-1.5 font-semibold">{matrix[1][1]}</td>
                </tr>
              </tbody>
            </table>
            <p className="mt-2 text-[11px] leading-relaxed text-muted">
              Top-right is false triggers. Bottom-left is times it did not hear you.
            </p>
          </Card>
        )}

        {model.realworld && (
          <Card
            title="Real-world sweep"
            subtitle="Replayed through the actual detector"
            action={
              <Button
                size="sm"
                variant="primary"
                onClick={async () => {
                  await api.models.applyThreshold(model.realworld!.recommended_threshold)
                  notify('Threshold applied')
                  onApplied()
                }}
              >
                Apply {model.realworld.recommended_threshold.toFixed(2)}
              </Button>
            }
          >
            <SweepChart evaluation={model.realworld} />
          </Card>
        )}

        <div className="grid gap-3 sm:grid-cols-2">
          {(['history', 'roc'] as const).map((plot) => (
            <img
              key={plot}
              src={api.models.plotUrl(plot, model.id)}
              alt={plot}
              className="surface-sunken w-full rounded-xl"
              onError={(event) => {
                event.currentTarget.style.display = 'none'
              }}
            />
          ))}
        </div>

        <p className="text-[11px] text-muted">
          Trained {relativeTime(model.created_at)} · {model.path}
        </p>
      </div>
    </Modal>
  )
}

function SweepChart({ evaluation }: { evaluation: RealWorldEval }) {
  const data = evaluation.sweep.map((row) => ({
    threshold: row.threshold,
    recall: (row.recall ?? 0) * 100,
    falseAccepts: row.false_accepts_per_hour ?? 0,
  }))

  // `meets_target` is false when nothing got under one false trigger an hour.
  // The recommendation is then the quietest setting available, not a good one,
  // and saying so matters more than showing a green tile.
  const met = evaluation.meets_target !== false

  return (
    <div className="mt-2">
      {!met && (
        <p className="mb-3 text-[11px] leading-relaxed text-amber-500">
          No setting on this model gets under one false trigger an hour. The
          recommendation below is simply its quietest — it needs more of the audio
          it fires on wrongly, recorded and labelled as background.
        </p>
      )}
      <div className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <StatTile
          label="Best threshold"
          value={evaluation.recommended_threshold.toFixed(2)}
          tone={met ? 'good' : 'warn'}
        />
        <StatTile label="Hears you" value={percent(evaluation.recall_at_recommended, 0)} />
        <StatTile
          label="False triggers"
          value={`${evaluation.false_accepts_per_hour ?? 0}/hr`}
          tone={(evaluation.false_accepts_per_hour ?? 0) <= 1 ? 'good' : 'bad'}
        />
        <StatTile
          label="Audio tested"
          value={`${evaluation.background_hours.toFixed(1)}h`}
          hint={`${evaluation.positive_clips} wake-word clips`}
        />
      </div>

      <ResponsiveContainer width="100%" height={180}>
        <LineChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: -20 }}>
          <CartesianGrid stroke="var(--border-subtle)" vertical={false} />
          <XAxis
            dataKey="threshold"
            stroke="var(--text-muted)"
            fontSize={10}
            tickLine={false}
            axisLine={false}
          />
          <YAxis
            yAxisId="left"
            stroke="var(--text-muted)"
            fontSize={10}
            tickLine={false}
            axisLine={false}
          />
          <YAxis
            yAxisId="right"
            orientation="right"
            stroke="var(--text-muted)"
            fontSize={10}
            tickLine={false}
            axisLine={false}
          />
          <Tooltip
            contentStyle={{
              background: 'var(--surface-raised)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 10,
              fontSize: 11,
            }}
          />
          <Line
            yAxisId="left"
            type="monotone"
            dataKey="recall"
            name="hears you (%)"
            stroke="#34d399"
            strokeWidth={2}
            dot={false}
          />
          <Line
            yAxisId="right"
            type="monotone"
            dataKey="falseAccepts"
            name="false triggers / hour"
            stroke="var(--color-accent-500)"
            strokeWidth={2}
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
      <p className="mt-1.5 text-[11px] leading-relaxed text-muted">
        Green is how often it hears you; orange is how often it fires when you did not speak. The
        best threshold is the lowest one that keeps orange near zero.
      </p>
    </div>
  )
}
