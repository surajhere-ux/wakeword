/**
 * Last line of defence against a blank page.
 *
 * React unmounts the whole tree when a render throws, which turns any single
 * bad field into an empty black window with no explanation and no way back --
 * exactly what happened when the server started sending a partial status
 * payload after Stop. The underlying bug is fixed, but a UI that can vanish
 * silently is a UI that will vanish again, so a render error now shows what
 * broke and offers a way out that is not "reload and hope".
 */

import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
  /** Shown in the heading, e.g. "the Live page". */
  where?: string
  /** Rendered instead of the default panel. */
  fallback?: (error: Error, reset: () => void) => ReactNode
}

interface State {
  error: Error | null
  stack: string
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null, stack: '' }

  static getDerivedStateFromError(error: Error): Partial<State> {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    // Keep it in the console too — the component stack is the useful half.
    console.error('Interface error', error, info.componentStack)
    this.setState({ stack: info.componentStack ?? '' })
  }

  private reset = () => this.setState({ error: null, stack: '' })

  render() {
    const { error } = this.state
    if (!error) return this.props.children
    if (this.props.fallback) return this.props.fallback(error, this.reset)

    return (
      <div className="mx-auto max-w-xl px-4 py-10">
        <div className="surface p-5">
          <h2 className="text-base font-semibold">
            Something in {this.props.where ?? 'the interface'} stopped working
          </h2>
          <p className="mt-1.5 text-xs leading-relaxed text-secondary">
            The detector itself is unaffected — this is only the display. Nothing has been
            lost.
          </p>

          <pre className="surface-sunken mt-3 max-h-40 overflow-auto rounded-xl p-3 text-[11px] leading-relaxed whitespace-pre-wrap">
            {error.message}
            {this.state.stack ? `\n${this.state.stack.trim().split('\n').slice(0, 6).join('\n')}` : ''}
          </pre>

          <div className="mt-4 flex flex-wrap gap-2">
            <button
              onClick={this.reset}
              className="rounded-xl bg-accent-500 px-3.5 py-2 text-sm font-medium text-white hover:bg-accent-600"
            >
              Try again
            </button>
            <button
              onClick={() => window.location.reload()}
              className="surface-sunken rounded-xl px-3.5 py-2 text-sm font-medium"
            >
              Reload the page
            </button>
          </div>
        </div>
      </div>
    )
  }
}
