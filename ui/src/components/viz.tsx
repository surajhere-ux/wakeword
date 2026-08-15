/** Canvas visualisations: score gauge, rolling chart, spectrogram, waveform. */

import { useEffect, useRef, type MutableRefObject } from 'react'
import { clsx } from '@/lib/format'
import type { ScorePoint } from '@/hooks/useLive'

function dpiCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D | null {
  const context = canvas.getContext('2d')
  if (!context) return null
  const ratio = window.devicePixelRatio || 1
  const { width, height } = canvas.getBoundingClientRect()
  if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
    canvas.width = Math.max(1, width * ratio)
    canvas.height = Math.max(1, height * ratio)
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0)
  return context
}

// ---------------------------------------------------------------------------
// Score gauge
// ---------------------------------------------------------------------------

export function ScoreGauge({
  score,
  threshold,
  active,
  phrase,
  listening,
}: {
  score: number
  threshold: number
  active: boolean
  phrase: string
  listening: boolean
}) {
  const fraction = Math.max(0, Math.min(1, score))
  const size = 168
  const stroke = 12
  const radius = (size - stroke) / 2
  const circumference = 2 * Math.PI * radius
  // Three-quarter arc, leaving a gap at the bottom.
  const arc = 0.75
  const offset = circumference * (1 - fraction * arc)
  // The tick is drawn pointing straight down and then rotated clockwise, while
  // the arc starts at the bottom-left (45 degrees round from down) and sweeps
  // 270 degrees. Getting this wrong parks the tick in the gap at the bottom
  // instead of on the ring, which is what it did before.
  const thresholdAngle = 45 + threshold * arc * 360

  return (
    <div className="relative mx-auto" style={{ width: size, height: size }}>
      {active && (
        <div className="animate-pulse-ring absolute inset-2 rounded-full border-2 border-accent-500" />
      )}
      <svg width={size} height={size} className="-rotate-[225deg]">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="var(--border-subtle)"
          strokeWidth={stroke}
          strokeDasharray={`${circumference * arc} ${circumference}`}
          strokeLinecap="round"
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={active ? 'var(--color-accent-500)' : 'var(--color-accent-400)'}
          strokeWidth={stroke}
          strokeDasharray={`${circumference} ${circumference}`}
          strokeDashoffset={offset}
          strokeLinecap="round"
          style={{ transition: 'stroke-dashoffset 90ms linear, stroke 200ms' }}
          opacity={listening ? 1 : 0.3}
        />
      </svg>

      {/* Threshold tick */}
      <div
        className="absolute top-1/2 left-1/2 h-0 w-0"
        style={{ transform: `rotate(${thresholdAngle}deg)` }}
      >
        <div
          className="absolute bg-[var(--text-primary)] opacity-60"
          style={{ width: 2, height: stroke + 6, left: -1, top: radius - stroke / 2 - 3 }}
        />
      </div>

      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <div
          className={clsx(
            'tabular text-4xl font-semibold tracking-tight',
            active ? 'text-accent-500' : listening ? '' : 'text-muted',
          )}
        >
          {listening ? fraction.toFixed(2) : '—'}
        </div>
        <div className="mt-0.5 text-[11px] font-medium tracking-wide text-muted uppercase">
          {listening ? (active ? 'detected' : `“${phrase}”`) : 'not listening'}
        </div>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Rolling score chart
// ---------------------------------------------------------------------------

export function ScoreChart({
  history,
  threshold,
  height = 96,
}: {
  history: ScorePoint[]
  threshold: number
  height?: number
}) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const context = dpiCanvas(canvas)
    if (!context) return

    const { width } = canvas.getBoundingClientRect()
    context.clearRect(0, 0, width, height)

    const y = (value: number) => height - value * (height - 6) - 3

    // Threshold line
    context.strokeStyle = 'rgba(249, 90, 22, 0.45)'
    context.lineWidth = 1
    context.setLineDash([4, 4])
    context.beginPath()
    context.moveTo(0, y(threshold))
    context.lineTo(width, y(threshold))
    context.stroke()
    context.setLineDash([])

    if (history.length < 2) return

    const step = width / Math.max(history.length - 1, 1)

    // Raw score, faint
    context.strokeStyle = 'rgba(143, 143, 157, 0.4)'
    context.lineWidth = 1
    context.beginPath()
    history.forEach((point, index) => {
      const px = index * step
      const py = y(point.raw)
      index === 0 ? context.moveTo(px, py) : context.lineTo(px, py)
    })
    context.stroke()

    // Smoothed score, filled
    const gradient = context.createLinearGradient(0, 0, 0, height)
    gradient.addColorStop(0, 'rgba(249, 90, 22, 0.28)')
    gradient.addColorStop(1, 'rgba(249, 90, 22, 0)')

    context.beginPath()
    context.moveTo(0, height)
    history.forEach((point, index) => context.lineTo(index * step, y(point.score)))
    context.lineTo((history.length - 1) * step, height)
    context.closePath()
    context.fillStyle = gradient
    context.fill()

    context.strokeStyle = 'var(--color-accent-500)'
    context.lineWidth = 2
    context.lineJoin = 'round'
    context.beginPath()
    history.forEach((point, index) => {
      const px = index * step
      const py = y(point.score)
      index === 0 ? context.moveTo(px, py) : context.lineTo(px, py)
    })
    context.stroke()
  }, [history, threshold, height])

  return <canvas ref={ref} className="w-full" style={{ height }} />
}

// ---------------------------------------------------------------------------
// Spectrogram
// ---------------------------------------------------------------------------

export function Spectrogram({
  melRef,
  height = 120,
  running,
}: {
  melRef: MutableRefObject<number[][]>
  height?: number
  running: boolean
}) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    let frame = 0

    const draw = () => {
      frame = requestAnimationFrame(draw)
      const canvas = ref.current
      if (!canvas) return
      const context = dpiCanvas(canvas)
      if (!context) return

      const { width } = canvas.getBoundingClientRect()
      const mel = melRef.current

      if (!running || !mel?.length) {
        context.clearRect(0, 0, width, height)
        return
      }

      const rows = mel.length
      const columns = mel[0]?.length ?? 0
      if (!columns) return

      // Normalise across the visible window so quiet rooms stay readable.
      let min = Infinity
      let max = -Infinity
      for (const row of mel) {
        for (const value of row) {
          if (value < min) min = value
          if (value > max) max = value
        }
      }
      const span = max - min || 1

      const cellWidth = width / columns
      const cellHeight = height / rows

      for (let r = 0; r < rows; r++) {
        const row = mel[r]
        for (let c = 0; c < columns; c++) {
          const t = (row[c] - min) / span
          context.fillStyle = heatColor(t)
          // Low frequencies at the bottom.
          context.fillRect(c * cellWidth, (rows - 1 - r) * cellHeight, cellWidth + 1, cellHeight + 1)
        }
      }
    }

    frame = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(frame)
  }, [melRef, height, running])

  return (
    <canvas
      ref={ref}
      className="surface-sunken w-full rounded-xl"
      style={{ height }}
      aria-label="Live spectrogram"
    />
  )
}

/** Perceptually ordered dark -> amber ramp. */
function heatColor(t: number): string {
  const value = Math.max(0, Math.min(1, t))
  if (value < 0.35) {
    const k = value / 0.35
    return `rgb(${Math.round(16 + k * 20)}, ${Math.round(16 + k * 26)}, ${Math.round(24 + k * 58)})`
  }
  if (value < 0.7) {
    const k = (value - 0.35) / 0.35
    return `rgb(${Math.round(36 + k * 173)}, ${Math.round(42 + k * 38)}, ${Math.round(82 - k * 42)})`
  }
  const k = (value - 0.7) / 0.3
  return `rgb(${Math.round(209 + k * 45)}, ${Math.round(80 + k * 130)}, ${Math.round(40 + k * 120)})`
}

// ---------------------------------------------------------------------------
// Level meter
// ---------------------------------------------------------------------------

export function LevelMeter({
  dbfs,
  gateThreshold,
  vertical,
}: {
  dbfs: number
  gateThreshold?: number
  vertical?: boolean
}) {
  // -70..0 dBFS is the useful range for a room microphone.
  const toFraction = (value: number) => Math.max(0, Math.min(1, (value + 70) / 70))
  const level = toFraction(dbfs)
  const gate = gateThreshold != null ? toFraction(gateThreshold) : null

  const tone =
    dbfs > -3 ? 'bg-rose-500' : dbfs > -12 ? 'bg-amber-500' : 'bg-emerald-500'

  return (
    <div
      className={clsx(
        'surface-sunken relative overflow-hidden rounded-full',
        vertical ? 'h-full w-2' : 'h-2 w-full',
      )}
    >
      <div
        className={clsx('absolute transition-[width,height] duration-75', tone)}
        style={
          vertical
            ? { bottom: 0, left: 0, right: 0, height: `${level * 100}%` }
            : { top: 0, bottom: 0, left: 0, width: `${level * 100}%` }
        }
      />
      {gate != null && (
        <div
          className="absolute bg-[var(--text-primary)] opacity-50"
          style={
            vertical
              ? { bottom: `${gate * 100}%`, left: 0, right: 0, height: 1.5 }
              : { left: `${gate * 100}%`, top: 0, bottom: 0, width: 1.5 }
          }
          title="Silence gate"
        />
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Waveform
// ---------------------------------------------------------------------------

export interface WindowMarker {
  /** Start of the region, as a fraction of the clip. */
  start: number
  /** Width of the region, as a fraction of the clip. */
  width: number
  /** Dimmed when the position was guessed rather than found. */
  confident: boolean
}

export function Waveform({
  peaks,
  progress = 0,
  height = 40,
  onSeek,
  window,
}: {
  peaks: number[]
  progress?: number
  height?: number
  onSeek?: (fraction: number) => void
  /**
   * The slice the model is actually trained on. A recording is always longer
   * than the model's window, so showing which part is used is the difference
   * between "this clip is labelled wake_word" and "the wake word is in the
   * part that gets used".
   */
  window?: WindowMarker | null
}) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const context = dpiCanvas(canvas)
    if (!context) return

    const { width } = canvas.getBoundingClientRect()
    context.clearRect(0, 0, width, height)
    if (!peaks.length) return

    // Everything outside the training window is drawn faint, so what the model
    // sees is obvious at a glance.
    if (window) {
      const x = window.start * width
      const w = Math.max(2, window.width * width)
      context.fillStyle = window.confident
        ? 'rgba(52, 211, 153, 0.13)'
        : 'rgba(245, 158, 11, 0.15)'
      context.fillRect(x, 0, w, height)
      context.strokeStyle = window.confident
        ? 'rgba(52, 211, 153, 0.6)'
        : 'rgba(245, 158, 11, 0.7)'
      context.lineWidth = 1
      context.setLineDash(window.confident ? [] : [3, 3])
      context.strokeRect(x + 0.5, 0.5, w - 1, height - 1)
      context.setLineDash([])
    }

    const barWidth = width / peaks.length
    const middle = height / 2

    peaks.forEach((peak, index) => {
      const fraction = index / peaks.length
      const inside =
        !window || (fraction >= window.start && fraction < window.start + window.width)
      const played = fraction <= progress
      context.globalAlpha = inside ? 1 : 0.32
      context.fillStyle = played ? 'var(--color-accent-500)' : 'var(--border-strong)'
      const barHeight = Math.max(1.5, peak * (height - 4))
      context.fillRect(index * barWidth, middle - barHeight / 2, Math.max(1, barWidth - 1), barHeight)
    })
    context.globalAlpha = 1
  }, [peaks, progress, height, window])

  return (
    <canvas
      ref={ref}
      className={clsx('w-full', onSeek && 'cursor-pointer')}
      style={{ height }}
      onClick={(event) => {
        if (!onSeek) return
        const rect = event.currentTarget.getBoundingClientRect()
        onSeek((event.clientX - rect.left) / rect.width)
      }}
    />
  )
}
