import { useRef, useState } from 'react'
import { api, type ClipLabel, type PackSummary } from '@/lib/api'
import { clsx, fileSize, LABEL_STYLES, relativeTime } from '@/lib/format'
import { useAsync, useJobs } from '@/hooks/useLive'
import {
  Badge,
  Button,
  Callout,
  Card,
  ConfirmDialog,
  EmptyState,
  Field,
  Input,
  Modal,
  ProgressBar,
  Spinner,
  StatTile,
  Toggle,
  useToast,
} from '@/components/ui'

export function SharePage({ jobs }: { jobs: ReturnType<typeof useJobs> }) {
  const { notify } = useToast()
  const network = useAsync(() => api.share.network())
  const packs = useAsync(() => api.share.packs())
  const collector = useAsync(() => api.share.collector())
  const stats = useAsync(() => api.data.stats())

  const [exportOpen, setExportOpen] = useState(false)
  const [staged, setStaged] = useState<Record<string, any> | null>(null)
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  const active = jobs.active
  const shareJob = jobs.jobs.find((job) =>
    ['export_pack', 'import_pack', 'build_collector'].includes(job.type),
  )

  const stage = async (file: File) => {
    const form = new FormData()
    form.append('pack', file)
    try {
      notify('Reading the pack…')
      setStaged(await api.share.inspect(form))
    } catch (error) {
      notify((error as Error).message, 'error')
    }
  }

  return (
    <div className="space-y-4">
      {shareJob && (shareJob.status === 'running' || shareJob.status === 'queued') && (
        <Card title={shareJob.title} subtitle={shareJob.message}>
          <ProgressBar value={shareJob.progress} indeterminate={shareJob.progress === 0} />
        </Card>
      )}

      {/* ---------------------------------------------------------------- */}
      <Card
        title="Get someone else to record for you"
        subtitle="They record and label; you import and train"
      >
        <ol className="space-y-3 text-xs leading-relaxed">
          <HowToStep n={1}>
            Build the collector app below and send them the single file.
          </HowToStep>
          <HowToStep n={2}>
            They run it on their PC. A window shows a QR code and a web address.
          </HowToStep>
          <HowToStep n={3}>
            They scan it with their phone on the same Wi-Fi, and work through the prompts.
          </HowToStep>
          <HowToStep n={4}>
            They press <strong>Export</strong> and send you the <code>.pepperpack</code> file.
          </HowToStep>
          <HowToStep n={5}>
            You drop it on the import box below. Their clips join yours, and you train on both.
          </HowToStep>
        </ol>

        <div className="mt-4 flex flex-wrap items-center gap-2">
          <Button
            variant="primary"
            loading={active?.type === 'build_collector'}
            disabled={!!active}
            onClick={async () => {
              try {
                await api.share.buildCollector()
                notify('Building — this takes a few minutes')
              } catch (error) {
                notify((error as Error).message, 'error')
              }
            }}
          >
            Build collector app
          </Button>

          {collector.data?.artifact && (
            <>
              <a href="/api/share/collector/download" download>
                <Button variant="secondary">
                  Download {collector.data.artifact.name} (
                  {fileSize(collector.data.artifact.size_mb)})
                </Button>
              </a>
              <span className="text-[11px] text-muted">
                built {relativeTime(collector.data.artifact.built_at)}
              </span>
            </>
          )}
        </div>

        {collector.data && !collector.data.pyinstaller_installed && (
          <Callout tone="info" title="No .exe builder installed">
            PyInstaller is not installed, so a portable ZIP will be produced instead — it works the
            same but needs Python on their machine. For a true single-file .exe, run{' '}
            <code>{collector.data.install_hint}</code> and build again.
          </Callout>
        )}
      </Card>

      {/* ---------------------------------------------------------------- */}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card
          title="Import a pack"
          subtitle="Drop a .pepperpack file someone sent you"
        >
          <div
            onDragOver={(event) => {
              event.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault()
              setDragging(false)
              const file = event.dataTransfer.files[0]
              if (file) void stage(file)
            }}
            onClick={() => fileInput.current?.click()}
            className={clsx(
              'flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-10 text-center transition-colors',
              dragging
                ? 'border-accent-500 bg-accent-500/5'
                : 'border-[var(--border-strong)] hover:border-accent-500/50',
            )}
          >
            <svg viewBox="0 0 24 24" className="mb-2 size-8 text-muted" fill="none"
                 stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3" />
            </svg>
            <p className="text-sm font-medium">Drop a pack here</p>
            <p className="mt-0.5 text-[11px] text-muted">or tap to choose a file</p>
          </div>
          <input
            ref={fileInput}
            type="file"
            accept=".pepperpack,.zip"
            hidden
            onChange={(event) => {
              const file = event.target.files?.[0]
              if (file) void stage(file)
              event.target.value = ''
            }}
          />
        </Card>

        <Card
          title="Export your data"
          subtitle="For backup, or so someone can review your clips"
          action={
            <Button size="sm" variant="primary" onClick={() => setExportOpen(true)}>
              Export
            </Button>
          }
        >
          {stats.data && (
            <div className="grid grid-cols-2 gap-2">
              <StatTile label="Clips" value={stats.data.total} />
              <StatTile
                label="Contributors"
                value={Object.keys(stats.data.by_contributor).length}
              />
            </div>
          )}
          {packs.data?.packs.length ? (
            <ul className="mt-3 space-y-1.5">
              {packs.data.packs.slice(0, 5).map((pack) => (
                <PackRow key={pack.name} pack={pack} onChanged={packs.reload} />
              ))}
            </ul>
          ) : (
            <p className="mt-3 text-[11px] text-muted">No packs exported yet.</p>
          )}
        </Card>
      </div>

      {/* ---------------------------------------------------------------- */}
      <Card title="Open this on your phone" subtitle="Same Wi-Fi, no install needed">
        {network.data ? (
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
            {network.data.qr && (
              <img
                src={network.data.qr}
                alt="QR code"
                className="size-36 shrink-0 self-center rounded-xl bg-white p-2"
              />
            )}
            <div className="min-w-0 flex-1">
              <p className="font-mono text-sm break-all">{network.data.lan}</p>
              <p className="mt-1 text-[11px] text-muted">
                Also reachable at {network.data.local} on this computer.
              </p>

              {network.data.microphone_warning && (
                <Callout tone="warn" title="Recording from a phone needs HTTPS">
                  {network.data.microphone_warning}
                  <div className="mt-2">
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={async () => {
                        const result = await api.share.toggleHttps(true)
                        notify(result.message, 'info')
                        network.reload()
                      }}
                    >
                      Turn on HTTPS
                    </Button>
                  </div>
                </Callout>
              )}

              {network.data.https_enabled && (
                <Callout tone="success" title="HTTPS is on">
                  Your phone will warn that the certificate is not trusted. Choose{' '}
                  <strong>Advanced → Proceed</strong>. The certificate is generated on this machine
                  and never leaves it.
                </Callout>
              )}
            </div>
          </div>
        ) : (
          <Spinner className="size-4 text-muted" />
        )}
      </Card>

      {/* ---------------------------------------------------------------- */}
      <Contributors />

      <ExportDialog
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        onDone={() => {
          setExportOpen(false)
          window.setTimeout(packs.reload, 1200)
        }}
      />

      <ImportDialog
        manifest={staged}
        onClose={() => setStaged(null)}
        onDone={() => {
          setStaged(null)
          window.setTimeout(() => {
            stats.reload()
            packs.reload()
          }, 1200)
        }}
      />
    </div>
  )
}

function HowToStep({ n, children }: { n: number; children: React.ReactNode }) {
  return (
    <li className="flex gap-2.5">
      <span className="surface-sunken grid size-5 shrink-0 place-items-center rounded-full text-[10px] font-semibold">
        {n}
      </span>
      <span className="text-secondary">{children}</span>
    </li>
  )
}

function PackRow({ pack, onChanged }: { pack: PackSummary; onChanged: () => void }) {
  const [confirmDelete, setConfirmDelete] = useState(false)
  return (
    <li className="surface-sunken flex items-center gap-2 rounded-lg px-2.5 py-2">
      <div className="min-w-0 flex-1">
        <p className="truncate text-xs font-medium">{pack.name}</p>
        <p className="text-[10px] text-muted">
          {pack.clip_count ?? '?'} clips · {fileSize(pack.size_mb)} ·{' '}
          {relativeTime(pack.modified)}
        </p>
      </div>
      <a href={api.share.downloadUrl(pack.name)} download>
        <Button size="sm" variant="ghost">
          Download
        </Button>
      </a>
      <Button size="sm" variant="ghost" onClick={() => setConfirmDelete(true)}>
        ✕
      </Button>
      <ConfirmDialog
        open={confirmDelete}
        title="Delete this pack file?"
        message="Only the exported .pepperpack file is removed. Your clips stay where they are."
        danger
        confirmLabel="Delete"
        onCancel={() => setConfirmDelete(false)}
        onConfirm={async () => {
          setConfirmDelete(false)
          await api.share.deletePack(pack.name)
          onChanged()
        }}
      />
    </li>
  )
}

function Contributors() {
  const contributors = useAsync(() => api.share.contributors())
  const rows = contributors.data?.contributors ?? []
  if (rows.length <= 1) return null

  return (
    <Card title="Who has contributed" padded={false}>
      <ul className="divide-y divide-[var(--border-subtle)]">
        {rows.map((row) => (
          <li key={row.name} className="flex items-center gap-3 px-4 py-2.5 sm:px-5">
            <span className="grid size-8 shrink-0 place-items-center rounded-full bg-accent-500/15 text-xs font-semibold text-accent-600 dark:text-accent-400">
              {row.name.slice(0, 2).toUpperCase()}
            </span>
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium">{row.name}</p>
              <p className="text-[11px] text-muted">
                {row.clips} clips · {row.wake_word} wake word
                {row.unreviewed ? ` · ${row.unreviewed} to review` : ''}
              </p>
            </div>
            <span className="shrink-0 text-[11px] text-muted">{relativeTime(row.last_seen)}</span>
          </li>
        ))}
      </ul>
    </Card>
  )
}

// ---------------------------------------------------------------------------

function ExportDialog({
  open,
  onClose,
  onDone,
}: {
  open: boolean
  onClose: () => void
  onDone: () => void
}) {
  const { notify } = useToast()
  const [name, setName] = useState('')
  const [labels, setLabels] = useState<ClipLabel[]>(['wake_word', 'hard_negative', 'background'])
  const [includeUnreviewed, setIncludeUnreviewed] = useState(false)
  const [busy, setBusy] = useState(false)

  const toggle = (label: ClipLabel) =>
    setLabels((current) =>
      current.includes(label) ? current.filter((l) => l !== label) : [...current, label],
    )

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="Export a data pack"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            loading={busy}
            disabled={!labels.length}
            onClick={async () => {
              setBusy(true)
              try {
                await api.share.export({
                  name: name || undefined,
                  labels,
                  include_unreviewed: includeUnreviewed,
                })
                notify('Packing in the background')
                onDone()
              } catch (error) {
                notify((error as Error).message, 'error')
              } finally {
                setBusy(false)
              }
            }}
          >
            Export
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <Field label="File name" hint="A date is added automatically if you leave this blank.">
          <Input value={name} onChange={(event) => setName(event.target.value)} placeholder="auto" />
        </Field>

        <div>
          <p className="mb-2 text-xs font-medium">What to include</p>
          <div className="flex flex-wrap gap-2">
            {(['wake_word', 'hard_negative', 'background', 'ignore'] as ClipLabel[]).map(
              (label) => (
                <button
                  key={label}
                  onClick={() => toggle(label)}
                  className={clsx(
                    'rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors',
                    labels.includes(label)
                      ? LABEL_STYLES[label].button
                      : 'border-[var(--border-subtle)] text-muted',
                  )}
                >
                  {LABEL_STYLES[label].name}
                </button>
              ),
            )}
          </div>
        </div>

        <Toggle
          label="Include unreviewed clips"
          description="Useful if you want somebody else to help you label them."
          checked={includeUnreviewed}
          onChange={setIncludeUnreviewed}
        />
      </div>
    </Modal>
  )
}

function ImportDialog({
  manifest,
  onClose,
  onDone,
}: {
  manifest: Record<string, any> | null
  onClose: () => void
  onDone: () => void
}) {
  const { notify } = useToast()
  const [contributor, setContributor] = useState('')
  const [reviewAll, setReviewAll] = useState(true)
  const [busy, setBusy] = useState(false)

  if (!manifest) return null

  const mismatch = manifest.wake_word_matches === false

  return (
    <Modal
      open
      onClose={onClose}
      title="Import this pack?"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            loading={busy}
            onClick={async () => {
              setBusy(true)
              try {
                await api.share.import({
                  path: manifest.staged_path,
                  contributor: contributor || undefined,
                  review_all: reviewAll,
                  allow_mismatch: mismatch,
                })
                notify('Importing in the background')
                onDone()
              } catch (error) {
                notify((error as Error).message, 'error')
              } finally {
                setBusy(false)
              }
            }}
          >
            Import
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-2">
          <StatTile label="Clips" value={manifest.clip_count ?? manifest.file_count ?? '?'} />
          <StatTile label="Size" value={fileSize(manifest.size_mb)} />
          <StatTile label="From" value={manifest.contributor ?? 'unknown'} />
          <StatTile label="Wake word" value={manifest.wake_word ?? '?'} />
        </div>

        {manifest.label_counts && (
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(manifest.label_counts as Record<string, number>).map(
              ([label, count]) => (
                <Badge
                  key={label}
                  className={LABEL_STYLES[label as ClipLabel]?.chip}
                >
                  {label.replace(/_/g, ' ')}: {count}
                </Badge>
              ),
            )}
          </div>
        )}

        {mismatch && (
          <Callout tone="warn" title="Different wake word">
            This pack is for “{manifest.wake_word}”, not yours. Importing it anyway is still
            useful — every clip becomes a negative example, which teaches your model not to fire on
            that word.
          </Callout>
        )}

        <Field
          label="Credit these clips to"
          hint="Leave blank to use the name in the pack."
        >
          <Input
            value={contributor}
            placeholder={manifest.contributor ?? 'friend'}
            onChange={(event) => setContributor(event.target.value)}
          />
        </Field>

        <Toggle
          label="Review their labels myself"
          description="Recommended. Their clips come in as unreviewed with their original label kept as a note, so confirming is quick."
          checked={reviewAll}
          onChange={setReviewAll}
        />

        <p className="text-[11px] leading-relaxed text-muted">
          Clips you already have are detected by their audio content and skipped, so importing the
          same pack twice is harmless.
        </p>
      </div>
    </Modal>
  )
}
