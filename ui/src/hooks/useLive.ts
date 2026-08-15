import { useCallback, useEffect, useRef, useState } from 'react'
import { io, type Socket } from 'socket.io-client'
import { api, type Job, type LiveStatus } from '@/lib/api'

let sharedSocket: Socket | null = null

/** One socket for the whole app, shared across pages. */
function socket(): Socket {
  if (!sharedSocket) {
    sharedSocket = io({ transports: ['websocket', 'polling'], reconnectionDelayMax: 4000 })
  }
  return sharedSocket
}

const MAX_HISTORY = 220

export interface ScorePoint {
  t: number
  score: number
  raw: number
}

/**
 * Live detector telemetry.
 *
 * Score history is kept in a ref and mirrored into state on a timer, so a
 * 10 Hz stream does not cause 10 React renders a second on a phone.
 */
export function useLive() {
  const [status, setStatus] = useState<LiveStatus | null>(null)
  const [connected, setConnected] = useState(false)
  const [flash, setFlash] = useState(0)

  const historyRef = useRef<ScorePoint[]>([])
  const [history, setHistory] = useState<ScorePoint[]>([])
  const melRef = useRef<number[][]>([])
  const lastDetection = useRef<number>(0)

  useEffect(() => {
    const connection = socket()

    const onFrame = (payload: LiveStatus) => {
      setStatus(payload)

      if (payload.is_running) {
        historyRef.current.push({
          t: Date.now(),
          score: payload.smoothed ?? 0,
          raw: payload.confidence ?? 0,
        })
        if (historyRef.current.length > MAX_HISTORY) historyRef.current.shift()
      }
      if (payload.mel?.length) melRef.current = payload.mel

      const newest = payload.recent_detections?.at(-1)
      if (newest && newest.timestamp > lastDetection.current) {
        lastDetection.current = newest.timestamp
        setFlash(Date.now())
      }
    }

    connection.on('connect', () => setConnected(true))
    connection.on('disconnect', () => setConnected(false))
    connection.on('frame', onFrame)

    api.live
      .status()
      .then(setStatus)
      .catch(() => undefined)

    const timer = window.setInterval(() => setHistory([...historyRef.current]), 120)

    return () => {
      connection.off('frame', onFrame)
      window.clearInterval(timer)
    }
  }, [])

  const refresh = useCallback(async () => {
    setStatus(await api.live.status())
  }, [])

  const clearHistory = useCallback(() => {
    historyRef.current = []
    setHistory([])
  }, [])

  return { status, history, mel: melRef, connected, flash, refresh, clearHistory }
}

/** Background job state, updated by socket pushes with a polling fallback. */
export function useJobs() {
  const [jobs, setJobs] = useState<Job[]>([])

  useEffect(() => {
    const connection = socket()

    const onJob = (payload: Job) => {
      setJobs((current) => {
        const index = current.findIndex((job) => job.id === payload.id)
        if (index === -1) return [payload, ...current].slice(0, 25)
        const next = [...current]
        next[index] = payload
        return next
      })
    }

    connection.on('job', onJob)
    api.train
      .jobs()
      .then((result) => setJobs(result.jobs))
      .catch(() => undefined)

    return () => {
      connection.off('job', onJob)
    }
  }, [])

  const active = jobs.find((job) => job.status === 'running' || job.status === 'queued') ?? null
  return { jobs, active, setJobs }
}

/** Simple data fetch with loading/error state and manual refresh. */
export function useAsync<T>(
  loader: () => Promise<T>,
  deps: unknown[] = [],
): { data: T | null; error: string | null; loading: boolean; reload: () => void } {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [nonce, setNonce] = useState(0)

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    loader()
      .then((result) => {
        if (!cancelled) {
          setData(result)
          setError(null)
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message)
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce])

  return { data, error, loading, reload: () => setNonce((n) => n + 1) }
}
