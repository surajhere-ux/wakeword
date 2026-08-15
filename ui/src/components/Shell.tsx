/** App chrome: sidebar on desktop, bottom tab bar on phones. */

import { useEffect, useState, type ReactNode } from 'react'
import { clsx } from '@/lib/format'
import { Badge } from '@/components/ui'

export type RouteId = 'live' | 'record' | 'data' | 'train' | 'models' | 'share' | 'settings'

export interface RouteDef {
  id: RouteId
  label: string
  short: string
  icon: ReactNode
  /** Shown in the mobile "More" sheet rather than the tab bar. */
  secondary?: boolean
}

const icon = (path: ReactNode) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"
       strokeLinecap="round" strokeLinejoin="round" className="size-5">
    {path}
  </svg>
)

export const ROUTES: RouteDef[] = [
  {
    id: 'live',
    label: 'Listen',
    short: 'Listen',
    icon: icon(<><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" /><path d="M19 10v2a7 7 0 0 1-14 0v-2" /><path d="M12 19v3" /></>),
  },
  {
    id: 'record',
    label: 'Record',
    short: 'Record',
    icon: icon(<><circle cx="12" cy="12" r="9" /><circle cx="12" cy="12" r="4" fill="currentColor" stroke="none" /></>),
  },
  {
    id: 'data',
    label: 'Review data',
    short: 'Data',
    icon: icon(<><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5" /><ellipse cx="12" cy="5" rx="9" ry="3" /><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3" /></>),
  },
  {
    id: 'train',
    label: 'Train',
    short: 'Train',
    icon: icon(<><path d="M12 3v3M5.6 5.6l2.1 2.1M3 12h3M18 12h3M16.3 7.7l2.1-2.1" /><path d="M9 21h6M10 17h4a4 4 0 0 0 .6-7.9A5 5 0 0 0 7.5 11 4 4 0 0 0 10 17Z" /></>),
  },
  {
    id: 'models',
    label: 'Models',
    short: 'Models',
    secondary: true,
    icon: icon(<><path d="m12 2 8.5 5v10L12 22 3.5 17V7Z" /><path d="M12 22V12M3.5 7 12 12l8.5-5" /></>),
  },
  {
    id: 'share',
    label: 'Share & import',
    short: 'Share',
    secondary: true,
    icon: icon(<><circle cx="18" cy="5" r="3" /><circle cx="6" cy="12" r="3" /><circle cx="18" cy="19" r="3" /><path d="m8.6 13.5 6.8 4M15.4 6.5l-6.8 4" /></>),
  },
  {
    id: 'settings',
    label: 'Settings',
    short: 'Settings',
    secondary: true,
    icon: icon(<><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-2.9 1.2V21a2 2 0 1 1-4 0v-.1A1.7 1.7 0 0 0 7 19.4a1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1A1.7 1.7 0 0 0 3 15a1.7 1.7 0 0 0-1.6-1H1a2 2 0 1 1 0-4h.1A1.7 1.7 0 0 0 2.7 9a1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1A1.7 1.7 0 0 0 7 4.6h.1A1.7 1.7 0 0 0 8.7 3V3a2 2 0 1 1 4 0v.1A1.7 1.7 0 0 0 15 4.6a1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.6 1.6H23a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1Z" /></>),
  },
]

const PRIMARY = ROUTES.filter((route) => !route.secondary)
const SECONDARY = ROUTES.filter((route) => route.secondary)

export function useRoute(): [RouteId, (id: RouteId) => void] {
  const read = (): RouteId => {
    const hash = window.location.hash.replace('#/', '').split('?')[0]
    return (ROUTES.find((route) => route.id === hash)?.id ?? 'live') as RouteId
  }

  const [route, setRoute] = useState<RouteId>(read)

  useEffect(() => {
    const onChange = () => setRoute(read())
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])

  return [
    route,
    (id: RouteId) => {
      window.location.hash = `#/${id}`
      setRoute(id)
      window.scrollTo({ top: 0 })
    },
  ]
}

export function Shell({
  route,
  navigate,
  status,
  jobBadge,
  reviewBadge,
  children,
}: {
  route: RouteId
  navigate: (id: RouteId) => void
  status: ReactNode
  jobBadge?: number
  reviewBadge?: number
  children: ReactNode
}) {
  const [moreOpen, setMoreOpen] = useState(false)
  const active = ROUTES.find((r) => r.id === route)!

  const badgeFor = (id: RouteId) =>
    id === 'data' && reviewBadge ? reviewBadge : id === 'train' && jobBadge ? jobBadge : undefined

  return (
    <div className="flex min-h-dvh">
      {/* Desktop sidebar */}
      <aside className="sticky top-0 hidden h-dvh w-56 shrink-0 flex-col border-r border-[var(--border-subtle)] px-3 py-4 lg:flex">
        <div className="mb-6 flex items-center gap-2.5 px-2">
          <Logo />
          <div className="min-w-0">
            <div className="text-sm font-semibold tracking-tight">Pepper</div>
            <div className="truncate text-[11px] text-muted">wake word studio</div>
          </div>
        </div>

        <nav className="flex flex-col gap-0.5">
          {ROUTES.map((item) => (
            <NavItem
              key={item.id}
              item={item}
              active={route === item.id}
              badge={badgeFor(item.id)}
              onClick={() => navigate(item.id)}
            />
          ))}
        </nav>

        <div className="mt-auto px-1">{status}</div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Mobile header */}
        <header className="pt-safe sticky top-0 z-30 border-b border-[var(--border-subtle)] backdrop-blur-md lg:hidden"
                style={{ background: 'var(--surface-overlay)' }}>
          <div className="flex h-14 items-center gap-3 px-4">
            <Logo />
            <h1 className="flex-1 truncate text-base font-semibold tracking-tight">{active.label}</h1>
            {status}
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 pt-4 pb-28 sm:px-6 lg:pt-8 lg:pb-12">
          {children}
        </main>
      </div>

      {/* Mobile tab bar */}
      <nav
        className="pb-safe fixed inset-x-0 bottom-0 z-40 border-t border-[var(--border-subtle)] backdrop-blur-md lg:hidden"
        style={{ background: 'var(--surface-overlay)' }}
      >
        <div className="flex">
          {PRIMARY.map((item) => (
            <TabItem
              key={item.id}
              item={item}
              active={route === item.id}
              badge={badgeFor(item.id)}
              onClick={() => navigate(item.id)}
            />
          ))}
          <TabItem
            item={{
              id: 'settings',
              label: 'More',
              short: 'More',
              icon: icon(<><circle cx="5" cy="12" r="1.6" /><circle cx="12" cy="12" r="1.6" /><circle cx="19" cy="12" r="1.6" /></>),
            }}
            active={SECONDARY.some((item) => item.id === route)}
            onClick={() => setMoreOpen(true)}
          />
        </div>
      </nav>

      {moreOpen && (
        <div className="fixed inset-0 z-50 flex items-end lg:hidden">
          <div className="absolute inset-0 bg-black/50" onClick={() => setMoreOpen(false)} />
          <div className="animate-slide-up pb-safe surface relative w-full rounded-b-none p-2">
            {SECONDARY.map((item) => (
              <NavItem
                key={item.id}
                item={item}
                active={route === item.id}
                onClick={() => {
                  navigate(item.id)
                  setMoreOpen(false)
                }}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function NavItem({
  item,
  active,
  badge,
  onClick,
}: {
  item: RouteDef
  active: boolean
  badge?: number
  onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      className={clsx(
        'flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors',
        active
          ? 'bg-accent-500/12 text-accent-600 dark:text-accent-400'
          : 'text-secondary hover:bg-[var(--surface-sunken)] hover:text-[var(--text-primary)]',
      )}
    >
      <span className={clsx(active && 'text-accent-500')}>{item.icon}</span>
      <span className="flex-1 text-left">{item.label}</span>
      {badge ? (
        <Badge className="border-accent-500/30 bg-accent-500/15 text-accent-600 dark:text-accent-400">
          {badge > 99 ? '99+' : badge}
        </Badge>
      ) : null}
    </button>
  )
}

function TabItem({
  item,
  active,
  badge,
  onClick,
}: {
  item: RouteDef
  active: boolean
  badge?: number
  onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      className={clsx(
        'relative flex flex-1 flex-col items-center gap-0.5 py-2.5 text-[10px] font-medium transition-colors',
        active ? 'text-accent-500' : 'text-muted',
      )}
    >
      {item.icon}
      <span>{item.short}</span>
      {badge ? (
        <span className="absolute top-1.5 right-[calc(50%-1.4rem)] min-w-4 rounded-full bg-accent-500 px-1 text-[9px] leading-4 font-bold text-white">
          {badge > 99 ? '99+' : badge}
        </span>
      ) : null}
    </button>
  )
}

function Logo() {
  return (
    <div className="grid size-8 shrink-0 place-items-center rounded-xl bg-accent-500 text-white">
      <svg viewBox="0 0 24 24" className="size-4.5" fill="none" stroke="currentColor" strokeWidth="2.2"
           strokeLinecap="round">
        <path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3Z" />
        <path d="M18 11v1a6 6 0 0 1-12 0v-1" />
      </svg>
    </div>
  )
}
