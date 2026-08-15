import { useEffect, useRef, useState } from 'react'
import { api, type LiveStatus } from '@/lib/api'
import { clsx, duration, percent } from '@/lib/format'
import { useLive } from '@/hooks/useLive'
import { LevelMeter, ScoreChart, ScoreGauge, Spectrogram } from '@/components/viz'
import {
  Badge,
  Button,
  Callout,
  Card,
  Select,
  Slider,
  StatTile,
  Toggle,
  useToast,
} from '@/components/ui'

export function LivePage({ live }: { live: ReturnType<typeof useLive> }) {
  const { status, history, mel, connected, flash } = live
  const { notify } = useToast()

  const [busy, setBusy] = useState(false)
  const [threshold, setThreshold] = useState(0.7)
  const [devices, setDevices] = useState<{ index: number; name: string }[]>([])
  const [selectedDevice, setSelectedDevice] = useState<string>('default')
  const [flashing, setFlashing] = useState(false)
  const touchedThreshold = useRef(false)

  const running = status?.is_running ?? false
  const active = (status?.smoothed ?? 0) >= (status?.effective_threshold ?? 1)

  // Follow the server's threshold until the user grabs the slider.
  useEffect(() => {
    if (status?.threshold != null && !touchedThreshold.current) setThreshold(status.threshold)
  }, [status?.threshold])

  useEffect(() => {
    api.live
      .devices()
      .then((result) => {
        setDevices(result.devices)
        setSelectedDevice(result.selected == null ? 'default' : String(result.selected))
      })
      .catch(() => undefined)
  }, [])

  useEffect(() => {
    if (!flash) return
    setFlashing(true)
    const timer = window.setTimeout(() => setFlashing(false), 620)
    return () => window.clearTimeout(timer)
  }, [flash])

  const toggleListening = async () => {
    setBusy(true)
    try {
      if (running) {
        await api.live.stop()
        notify('Stopped listening')
      } else {
        await api.live.start()
        notify('Listening', 'success')
      }
      await live.refresh()
    } catch (error) {
      notify((error as Error).message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const judge = async (correct: boolean) => {
    try {
      const result = correct ? await api.live.confirm() : await api.live.falsePositive()
      notify(
        result.labelled_clip
          ? correct
            ? 'Saved as a wake-word example'
            : 'Saved as a false trigger — it will be trained against'
          : 'Noted, but no clip was captured for it',
        correct ? 'success' : 'info',
      )
    } catch (error) {
      notify((error as Error).message, 'error')
    }
  }

  return (
    <div className="space-y-4">
      {!connected && (
        <Callout tone="warn" title="Not connected">
          Lost the connection to the server. Live values are frozen; it will reconnect
          automatically.
        </Callout>
      )}

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="space-y-4">
          <Card padded={false} className={clsx(flashing && 'animate-flash')}>
            <div className="px-4 pt-6 pb-4 sm:px-6">
              <ScoreGauge
                score={status?.smoothed ?? 0}
                threshold={status?.effective_threshold ?? threshold}
                active={active}
                phrase={status?.phrase ?? 'pepper'}
                listening={running}
              />

              <div className="mt-5 flex flex-col items-center gap-3">
                <Button
                  size="lg"
                  variant={running ? 'secondary' : 'primary'}
                  loading={busy}
                  onClick={toggleListening}
                  className="w-full max-w-xs"
                >
                  {running ? (
                    <>
                      <span className="size-2.5 rounded-sm bg-current" />
                      Stop listening
                    </>
                  ) : (
                    <>
                      <span className="size-2.5 rounded-full bg-current" />
                      Start listening
                    </>
                  )}
                </Button>

                {running && (
                  <div className="flex w-full max-w-xs gap-2">
                    <Button variant="success" size="sm" className="flex-1" onClick={() => judge(true)}>
                      That was right
                    </Button>
                    <Button variant="danger" size="sm" className="flex-1" onClick={() => judge(false)}>
                      Wrong trigger
                    </Button>
                  </div>
                )}
              </div>
            </div>

            <div className="border-t border-[var(--border-subtle)] px-4 pt-3 pb-4 sm:px-6">
              <div className="mb-1.5 flex items-center justify-between text-[11px] text-muted">
                <span>Confidence over the last ~25 seconds</span>
                <span className="tabular">raw {(status?.confidence ?? 0).toFixed(3)}</span>
              </div>
              <ScoreChart history={history} threshold={status?.effective_threshold ?? threshold} />
            </div>
          </Card>

          <Card title="What the model hears" subtitle="Mel spectrogram, low frequencies at the bottom">
            <Spectrogram melRef={mel} running={running} />
            <div className="mt-3 flex items-center gap-3">
              <span className="w-16 shrink-0 text-[11px] text-muted">Input</span>
              <LevelMeter
                dbfs={status?.vad?.level_dbfs ?? -100}
                gateThreshold={status?.vad?.min_rms_dbfs}
              />
              <span className="tabular w-14 shrink-0 text-right text-[11px] text-muted">
                {(status?.vad?.level_dbfs ?? -100).toFixed(0)} dB
              </span>
            </div>
            {status?.vad?.enabled && (
              <p className="mt-2 text-[11px] leading-relaxed text-muted">
                The mark on the meter is the silence gate. Below it the model is skipped entirely,
                which saves CPU and prevents noise-driven triggers.
              </p>
            )}
          </Card>

          <DetectionFeed status={status} running={running} />
        </div>

        <div className="space-y-4">
          <Card title="Sensitivity">
            <div className="mb-2 flex items-baseline justify-between">
              <span className="tabular text-2xl font-semibold">{threshold.toFixed(2)}</span>
              <span className="text-[11px] text-muted">
                {threshold < 0.5
                  ? 'triggers easily'
                  : threshold > 0.8
                    ? 'very strict'
                    : 'balanced'}
              </span>
            </div>
            <Slider
              value={threshold}
              min={0.1}
              max={0.95}
              step={0.01}
              onChange={(value) => {
                touchedThreshold.current = true
                setThreshold(value)
                void api.live.setThreshold(value)
              }}
              onCommit={(value) => void api.live.setThreshold(value, true)}
              marks={[
                { value: 0.1, label: 'Sensitive' },
                { value: 0.95, label: 'Strict' },
              ]}
            />
            <p className="mt-2.5 text-[11px] leading-relaxed text-muted">
              Lower catches more but fires on more wrong things. Raise it if music sets it off.
              The Models page can measure the right value instead of guessing.
            </p>
            {status?.effective_threshold != null &&
              Math.abs(status.effective_threshold - threshold) > 0.005 && (
                <p className="mt-2 text-[11px] text-amber-500">
                  Currently running at {status.effective_threshold.toFixed(2)} — raised
                  automatically because the room is noisy.
                </p>
              )}
          </Card>

          <Card title="Session">
            <div className="grid grid-cols-2 gap-2">
              <StatTile label="Detections" value={status?.detections?.total_detections ?? 0} />
              <StatTile
                label="Wrong"
                value={status?.detections?.false_positives ?? 0}
                tone={(status?.detections?.false_positives ?? 0) > 0 ? 'warn' : 'neutral'}
                hint={percent(status?.detections?.fp_rate ?? 0) + ' of triggers'}
              />
              <StatTile
                label="CPU"
                value={
                  status?.cpu_percent_machine != null
                    ? `${status.cpu_percent_machine}%`
                    : status?.cpu_percent != null
                      ? `${status.cpu_percent}%`
                      : '—'
                }
                tone={(status?.cpu_percent_machine ?? 0) > 10 ? 'warn' : 'good'}
                hint={status?.cpu_percent_machine != null ? 'of this PC' : 'this process'}
              />
              <StatTile
                label="Inference"
                value={status?.inference_ms != null ? `${status.inference_ms.toFixed(1)}ms` : '—'}
                hint="80ms budget"
              />
              <StatTile label="Uptime" value={duration(status?.uptime_s)} />
              <StatTile
                label="Clips saved"
                value={status?.capture?.saved ?? 0}
                hint={status?.capture?.skipped ? `${status.capture.skipped} skipped` : 'this session'}
              />
            </div>
          </Card>

          <Card title="Microphone">
            <Select
              value={selectedDevice}
              onChange={async (event) => {
                const value = event.target.value
                setSelectedDevice(value)
                try {
                  await api.live.setDevice(value === 'default' ? null : Number(value))
                  notify('Microphone changed')
                } catch (error) {
                  notify((error as Error).message, 'error')
                }
              }}
            >
              <option value="default">System default</option>
              {devices.map((device) => (
                <option key={device.index} value={device.index}>
                  {device.name}
                </option>
              ))}
            </Select>
          </Card>

          <Card title="Mode">
            <Toggle
              label="Deploy mode"
              description="Stop collecting clips and telemetry. Use this once the model is good — it is the lowest-CPU state."
              checked={status?.deploy_mode ?? false}
              onChange={async (value) => {
                await api.live.deployMode(value)
                await live.refresh()
                notify(value ? 'Deploy mode on' : 'Deploy mode off')
              }}
            />
            <Toggle
              label="Collect clips while listening"
              description="Automatically saves triggers, near misses and occasional background audio for you to review later."
              checked={status?.capture_enabled ?? false}
              disabled={status?.deploy_mode}
              onChange={async (value) => {
                await api.live.setCapture(value)
                await live.refresh()
              }}
            />
          </Card>

          <RuntimeCard status={status} />
        </div>
      </div>
    </div>
  )
}

/**
 * Lives in the left column, under the spectrogram.
 *
 * It used to sit full-width below the whole grid, which on a desktop left a
 * screen-height hole between the spectrogram and it -- the right column is much
 * taller than the left, and nothing filled the gap.
 */
function DetectionFeed({ status, running }: { status: LiveStatus | null; running: boolean }) {
  const events = status?.recent_detections ?? []

  return (
    <Card title="Recent detections" padded={false}>
      {events.length ? (
        <ul className="divide-y divide-[var(--border-subtle)]">
          {[...events].reverse().map((event) => (
            <li key={event.timestamp} className="flex items-center gap-3 px-4 py-2.5 sm:px-5">
              <span
                className={clsx(
                  'size-2 shrink-0 rounded-full',
                  event.false_positive ? 'bg-rose-500' : 'bg-emerald-500',
                )}
              />
              <span className="tabular text-sm">{event.time_str}</span>
              <span className="tabular text-xs text-muted">peak {event.peak.toFixed(3)}</span>
              {event.false_positive && (
                <Badge className="border-rose-500/30 bg-rose-500/15 text-rose-500">
                  marked wrong
                </Badge>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <p className="px-5 py-8 text-center text-xs text-muted">
          {running ? `Say “${status?.phrase ?? 'the wake word'}” to test it.` : 'Start listening to test the model.'}
        </p>
      )}
    </Card>
  )
}

function RuntimeCard({ status }: { status: LiveStatus | null }) {
  if (!status?.provider) return null

  const rows: [string, string][] = [
    ['Compute', status.provider.replace('ExecutionProvider', '')],
    ['Front-end', `v${status.frontend_version ?? '?'}`],
    ['Frames run', String(status.frames_processed ?? 0)],
    ['Frames skipped', String(status.frames_skipped ?? 0)],
  ]
  if (status.cpu_percent != null) {
    // The Session tile shows the share of the machine, which is the number
    // that answers "is this eating my computer". This is the raw psutil
    // figure behind it, for anyone comparing against Task Manager.
    rows.push(['CPU', `${status.cpu_percent}% of one core`])
  }

  return (
    <Card title="Runtime">
      <dl className="space-y-1.5 text-xs">
        {rows.map(([label, value]) => (
          <div key={label} className="flex justify-between gap-3">
            <dt className="text-muted">{label}</dt>
            <dd className="tabular truncate font-medium">{value}</dd>
          </div>
        ))}
      </dl>
      {status.provider_fallback && (
        <p className="mt-2.5 text-[11px] leading-relaxed text-amber-500">
          {status.provider_fallback.requested.replace('ExecutionProvider', '')} was requested
          but could not load, so this is running on the processor. Settings → Performance
          explains why and can fix it.
        </p>
      )}
      {status.frontend_version === 1 && (
        <p className="mt-2.5 text-[11px] leading-relaxed text-amber-500">
          This model uses the original front-end with no noise normalisation. Retraining will
          switch it to PCEN, which is what makes it survive music.
        </p>
      )}
    </Card>
  )
}
