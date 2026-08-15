/**
 * What a contributor sees when they run the collector executable.
 *
 * Three screens only: record, review what you recorded, export. No model, no
 * training, no settings — nothing that would make somebody helping you out
 * have to understand the project.
 */

import { useEffect, useState } from 'react'
import { api } from '@/lib/api'
import { clsx, fileSize } from '@/lib/format'
import { RecordPage } from '@/pages/Record'
import { DataPage } from '@/pages/Data'
import { Button, Callout, Card, EmptyState, Field, Input, StatTile, useToast } from '@/components/ui'
import { useAsync } from '@/hooks/useLive'

type Tab = 'record' | 'review' | 'send'

export function CollectorApp() {
  const [tab, setTab] = useState<Tab>('record')
  const info = useAsync(() => api.collectorInfo())

  const tabs: { id: Tab; label: string }[] = [
    { id: 'record', label: 'Record' },
    { id: 'review', label: 'Check' },
    { id: 'send', label: 'Send back' },
  ]

  return (
    <div className="flex min-h-dvh flex-col">
      <header
        className="pt-safe sticky top-0 z-30 border-b border-[var(--border-subtle)] backdrop-blur-md"
        style={{ background: 'var(--surface-overlay)' }}
      >
        <div className="mx-auto flex h-14 w-full max-w-3xl items-center gap-3 px-4">
          <div className="grid size-8 place-items-center rounded-xl bg-accent-500 text-white">
            <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
              <path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3Z" />
              <path d="M18 11v1a6 6 0 0 1-12 0v-1" />
            </svg>
          </div>
          <div className="min-w-0 flex-1">
            <h1 className="truncate text-sm font-semibold">Voice recorder</h1>
            <p className="truncate text-[11px] text-muted">
              helping train “{info.data?.wake_word ?? '…'}”
            </p>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-3xl flex-1 px-4 pt-4 pb-24">
        {tab === 'record' && (
          <>
            <Welcome wakeWord={info.data?.wake_word ?? 'the wake word'} />
            <RecordPage collectorMode />
          </>
        )}
        {tab === 'review' && <DataPage collectorMode />}
        {tab === 'send' && <SendBack onDone={info.reload} />}
      </main>

      <nav
        className="pb-safe fixed inset-x-0 bottom-0 z-40 border-t border-[var(--border-subtle)] backdrop-blur-md"
        style={{ background: 'var(--surface-overlay)' }}
      >
        <div className="mx-auto flex max-w-3xl">
          {tabs.map((item) => (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={clsx(
                'flex-1 py-3.5 text-xs font-semibold transition-colors',
                tab === item.id ? 'text-accent-500' : 'text-muted',
              )}
            >
              {item.label}
            </button>
          ))}
        </div>
      </nav>
    </div>
  )
}

function Welcome({ wakeWord }: { wakeWord: string }) {
  const [dismissed, setDismissed] = useState(
    () => localStorage.getItem('pepper.collector.welcomed') === '1',
  )
  if (dismissed) return null

  return (
    <div className="mb-4">
      <Callout tone="info" title="Thanks for helping">
        <p>
          You are recording short voice clips so a friend's voice assistant learns to recognise the
          word <strong>“{wakeWord}”</strong> — and, just as importantly, learns what is{' '}
          <em>not</em> it.
        </p>
        <p className="mt-2">
          Nothing is uploaded anywhere. Everything stays on this computer until you press{' '}
          <strong>Send back</strong>, which makes one file for you to send them however you like.
        </p>
        <div className="mt-2.5">
          <Button
            size="sm"
            variant="secondary"
            onClick={() => {
              localStorage.setItem('pepper.collector.welcomed', '1')
              setDismissed(true)
            }}
          >
            Got it
          </Button>
        </div>
      </Callout>
    </div>
  )
}

function SendBack({ onDone }: { onDone: () => void }) {
  const { notify } = useToast()
  const info = useAsync(() => api.collectorInfo())
  const [name, setName] = useState(() => localStorage.getItem('pepper.contributor') || '')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<{
    download_url: string
    clip_count: number
    size_mb: number
    folder: string
  } | null>(null)

  useEffect(() => {
    if (!name && info.data?.contributor) setName(info.data.contributor)
  }, [info.data, name])

  const stats = (info.data as any)?.stats
  const total = stats?.total ?? 0

  if (result) {
    return (
      <Card>
        <EmptyState
          icon="📦"
          title="Your file is ready"
          description={
            <>
              {result.clip_count} clips, {fileSize(result.size_mb)}. Send this file to your friend
              however is easiest — chat, email, or a USB stick.
            </>
          }
          action={
            <div className="flex flex-col items-center gap-3">
              <a href={result.download_url} download>
                <Button variant="primary" size="lg">
                  Save the file
                </Button>
              </a>
              <p className="max-w-xs text-[11px] leading-relaxed text-muted">
                It is also already saved on this computer at:
                <br />
                <code className="break-all">{result.folder}</code>
              </p>
              <Button variant="ghost" size="sm" onClick={() => setResult(null)}>
                Record some more
              </Button>
            </div>
          }
        />
      </Card>
    )
  }

  return (
    <div className="space-y-4">
      <Card title="Send your recordings back">
        {total === 0 ? (
          <EmptyState
            title="Nothing recorded yet"
            description="Go to Record and work through a session first."
          />
        ) : (
          <>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <StatTile label="Clips" value={total} />
              <StatTile label="Wake word" value={stats?.by_label?.wake_word ?? 0} tone="good" />
              <StatTile label="Not it" value={stats?.by_label?.hard_negative ?? 0} />
              <StatTile label="Background" value={stats?.by_label?.background ?? 0} />
            </div>

            <div className="mt-4">
              <Field label="Your name" hint="So they know whose voice these are.">
                <Input
                  value={name}
                  placeholder="e.g. Alex"
                  maxLength={40}
                  onChange={(event) => {
                    setName(event.target.value)
                    localStorage.setItem('pepper.contributor', event.target.value)
                  }}
                />
              </Field>
            </div>

            <Button
              className="mt-4 w-full"
              size="lg"
              variant="primary"
              loading={busy}
              disabled={!name.trim()}
              onClick={async () => {
                setBusy(true)
                try {
                  await fetch('/api/collector/contributor', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name: name.trim() }),
                  })
                  const response = await fetch('/api/collector/export', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({}),
                  })
                  const data = await response.json()
                  if (!response.ok) throw new Error(data.error ?? 'Export failed')
                  setResult(data)
                  onDone()
                } catch (error) {
                  notify((error as Error).message, 'error')
                } finally {
                  setBusy(false)
                }
              }}
            >
              Make the file
            </Button>
          </>
        )}
      </Card>

      <Callout tone="info" title="Before you send">
        Have a quick listen on the <strong>Check</strong> tab. Delete anything where you coughed,
        got interrupted, or said the wrong thing — bad clips hurt more than missing ones.
      </Callout>
    </div>
  )
}
