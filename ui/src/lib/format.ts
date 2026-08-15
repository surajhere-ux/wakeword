import type { ClipLabel } from './api'

export function duration(seconds: number | null | undefined): string {
  if (seconds == null) return '—'
  if (seconds < 60) return `${seconds.toFixed(1)}s`
  const minutes = Math.floor(seconds / 60)
  if (minutes < 60) return `${minutes}m ${Math.round(seconds % 60)}s`
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m`
}

export function compactNumber(value: number | null | undefined): string {
  if (value == null) return '—'
  if (Math.abs(value) >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`
  if (Math.abs(value) >= 1_000) return `${(value / 1_000).toFixed(1)}k`
  return String(value)
}

export function percent(value: number | null | undefined, digits = 0): string {
  if (value == null || Number.isNaN(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

export function relativeTime(iso: string | number | null | undefined): string {
  if (!iso) return '—'
  const time = typeof iso === 'number' ? iso * 1000 : Date.parse(iso)
  if (Number.isNaN(time)) return '—'

  const seconds = (Date.now() - time) / 1000
  if (seconds < 60) return 'just now'
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`
  if (seconds < 604800) return `${Math.floor(seconds / 86400)}d ago`
  return new Date(time).toLocaleDateString()
}

export function fileSize(mb: number | null | undefined): string {
  if (mb == null) return '—'
  return mb < 1 ? `${Math.round(mb * 1024)} KB` : `${mb.toFixed(1)} MB`
}

interface LabelStyle {
  name: string
  short: string
  /** Tailwind classes for a filled chip. */
  chip: string
  /** Tailwind classes for the selectable button. */
  button: string
  dot: string
  key: string
}

export const LABEL_STYLES: Record<ClipLabel, LabelStyle> = {
  wake_word: {
    name: 'Wake word',
    short: 'Wake',
    chip: 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30',
    button: 'bg-emerald-500 text-white hover:bg-emerald-600 border-emerald-500',
    dot: 'bg-emerald-500',
    key: '1',
  },
  hard_negative: {
    name: 'Not the wake word',
    short: 'Not it',
    chip: 'bg-rose-500/15 text-rose-600 dark:text-rose-400 border-rose-500/30',
    button: 'bg-rose-500 text-white hover:bg-rose-600 border-rose-500',
    dot: 'bg-rose-500',
    key: '2',
  },
  background: {
    name: 'Background / music',
    short: 'Backgrnd',
    chip: 'bg-sky-500/15 text-sky-600 dark:text-sky-400 border-sky-500/30',
    button: 'bg-sky-500 text-white hover:bg-sky-600 border-sky-500',
    dot: 'bg-sky-500',
    key: '3',
  },
  ignore: {
    name: 'Unusable',
    short: 'Skip',
    chip: 'bg-ink-500/15 text-ink-500 dark:text-ink-400 border-ink-500/30',
    button: 'bg-ink-600 text-white hover:bg-ink-700 border-ink-600',
    dot: 'bg-ink-500',
    key: '4',
  },
  unreviewed: {
    name: 'Not reviewed',
    short: 'New',
    chip: 'bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/30',
    button: 'bg-amber-500 text-white hover:bg-amber-600 border-amber-500',
    dot: 'bg-amber-500',
    key: '5',
  },
}

export const REVIEW_LABELS: ClipLabel[] = ['wake_word', 'hard_negative', 'background', 'ignore']

export function scoreColor(score: number, threshold: number): string {
  if (score >= threshold) return 'text-accent-500'
  if (score >= threshold * 0.6) return 'text-amber-500'
  return 'text-secondary'
}

export function clsx(...values: (string | false | null | undefined)[]): string {
  return values.filter(Boolean).join(' ')
}
