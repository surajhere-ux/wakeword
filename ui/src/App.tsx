import { lazy, Suspense, useEffect, useState } from 'react'
import { api, type ClipStats } from '@/lib/api'
import { clsx } from '@/lib/format'
import { useJobs, useLive } from '@/hooks/useLive'
import { Shell, useRoute } from '@/components/Shell'
import { ErrorBoundary } from '@/components/ErrorBoundary'
import { Spinner, ToastProvider } from '@/components/ui'
import { LivePage } from '@/pages/Live'
import { RecordPage } from '@/pages/Record'
import { DataPage } from '@/pages/Data'
import { SharePage } from '@/pages/Share'
import { SettingsPage } from '@/pages/Settings'
import { CollectorApp } from '@/CollectorApp'

// Charts are a third of the bundle and only these two screens need them, so
// they are fetched on first visit rather than on every page load.
const TrainPage = lazy(() => import('@/pages/Train').then((m) => ({ default: m.TrainPage })))
const ModelsPage = lazy(() => import('@/pages/Models').then((m) => ({ default: m.ModelsPage })))

function PageFallback() {
  return (
    <div className="flex justify-center py-24">
      <Spinner className="size-6 text-muted" />
    </div>
  )
}

export default function App() {
  const [mode, setMode] = useState<'loading' | 'studio' | 'collector'>('loading')

  // The collector executable serves this same bundle with a reduced API.
  useEffect(() => {
    api.collectorInfo()
      .then(() => setMode('collector'))
      .catch(() => setMode('studio'))
  }, [])

  if (mode === 'loading') {
    return (
      <div className="grid min-h-dvh place-items-center">
        <div className="size-8 animate-spin rounded-full border-2 border-[var(--border-strong)] border-t-accent-500" />
      </div>
    )
  }

  return (
    <ErrorBoundary>
      <ToastProvider>{mode === 'collector' ? <CollectorApp /> : <Studio />}</ToastProvider>
    </ErrorBoundary>
  )
}

function Studio() {
  const [route, navigate] = useRoute()
  const live = useLive()
  const jobs = useJobs()
  const [stats, setStats] = useState<ClipStats | null>(null)

  const refreshStats = () => api.data.stats().then(setStats).catch(() => undefined)

  useEffect(() => {
    void refreshStats()
    const timer = window.setInterval(refreshStats, 20000)
    return () => window.clearInterval(timer)
  }, [])

  return (
    <Shell
      route={route}
      navigate={navigate}
      status={<StatusPill live={live} />}
      jobBadge={jobs.active ? 1 : 0}
      reviewBadge={stats?.unreviewed ?? 0}
    >
      {/* Keyed per route so recovering from one page's error does not leave
          the next page rendering the failed state. The boundary sits inside
          the Shell so navigation always survives. */}
      <ErrorBoundary key={route} where={`the ${route} page`}>
        <Suspense fallback={<PageFallback />}>
          {route === 'live' && <LivePage live={live} />}
          {route === 'record' && <RecordPage />}
          {route === 'data' && <DataPage />}
          {route === 'train' && <TrainPage jobs={jobs} />}
          {route === 'models' && <ModelsPage />}
          {route === 'share' && <SharePage jobs={jobs} />}
          {route === 'settings' && (
            <SettingsPage onWakeWordChanged={() => window.location.reload()} />
          )}
        </Suspense>
      </ErrorBoundary>
    </Shell>
  )
}

function StatusPill({ live }: { live: ReturnType<typeof useLive> }) {
  const running = live.status?.is_running ?? false
  const connected = live.connected

  return (
    <div className="surface-sunken flex items-center gap-2 rounded-full px-2.5 py-1.5">
      <span className="relative flex size-2">
        {running && connected && (
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-emerald-400 opacity-70" />
        )}
        <span
          className={clsx(
            'relative inline-flex size-2 rounded-full',
            !connected ? 'bg-rose-500' : running ? 'bg-emerald-500' : 'bg-ink-400',
          )}
        />
      </span>
      <span className="text-[11px] font-medium whitespace-nowrap">
        {!connected ? 'Offline' : running ? 'Listening' : 'Stopped'}
      </span>
    </div>
  )
}
