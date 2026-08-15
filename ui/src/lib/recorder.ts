/**
 * Browser microphone capture.
 *
 * Records raw PCM through the Web Audio API, resamples to 16 kHz mono, and
 * encodes a WAV in the browser. MediaRecorder would be less code but produces
 * WebM/Opus, which would need a decoder on the Python side; this way a phone
 * and a laptop both upload the exact 16-bit PCM the model was trained on.
 */

export const TARGET_SAMPLE_RATE = 16000

export interface RecorderLevel {
  /** Peak amplitude, 0..1 */
  peak: number
  /** RMS level in dBFS, -100..0 */
  dbfs: number
}

export class MicrophoneUnavailable extends Error {
  constructor(
    message: string,
    public reason: 'insecure' | 'denied' | 'missing' | 'unknown',
  ) {
    super(message)
    this.name = 'MicrophoneUnavailable'
  }
}

/**
 * `getUserMedia` only exists in a secure context. On a LAN address over plain
 * http the API is simply absent, which otherwise surfaces as a confusing
 * "undefined is not a function".
 */
export function microphoneSupport(): { supported: boolean; reason?: string } {
  if (window.isSecureContext && typeof navigator.mediaDevices?.getUserMedia === 'function') {
    return { supported: true }
  }
  if (!window.isSecureContext) {
    return {
      supported: false,
      reason:
        'Your browser blocks microphone access on this address because it is not HTTPS. ' +
        'Turn on HTTPS in Settings, then reopen this page.',
    }
  }
  return { supported: false, reason: 'This browser does not support microphone recording.' }
}

export class AudioRecorder {
  private context: AudioContext | null = null
  private stream: MediaStream | null = null
  private source: MediaStreamAudioSourceNode | null = null
  private processor: ScriptProcessorNode | null = null
  private analyser: AnalyserNode | null = null
  private chunks: Float32Array[] = []
  private recording = false

  get isRecording() {
    return this.recording
  }

  get sampleRate() {
    return this.context?.sampleRate ?? 48000
  }

  /** Opens the microphone once and keeps it open between takes. */
  async open(deviceId?: string): Promise<void> {
    const support = microphoneSupport()
    if (!support.supported) {
      throw new MicrophoneUnavailable(support.reason!, window.isSecureContext ? 'missing' : 'insecure')
    }
    if (this.context) return

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          channelCount: 1,
          // Off on purpose: the detector runs on raw microphone audio, so
          // training on browser-processed audio would create a mismatch.
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      })
    } catch (error) {
      const name = (error as DOMException)?.name
      if (name === 'NotAllowedError' || name === 'SecurityError') {
        throw new MicrophoneUnavailable(
          'Microphone permission was refused. Allow it in your browser settings and reload.',
          'denied',
        )
      }
      if (name === 'NotFoundError') {
        throw new MicrophoneUnavailable('No microphone was found on this device.', 'missing')
      }
      throw new MicrophoneUnavailable(String(error), 'unknown')
    }

    this.context = new AudioContext()
    await this.context.resume()

    this.source = this.context.createMediaStreamSource(this.stream)
    this.analyser = this.context.createAnalyser()
    this.analyser.fftSize = 1024
    this.analyser.smoothingTimeConstant = 0.4
    this.source.connect(this.analyser)

    // ScriptProcessor is deprecated but works identically across every mobile
    // browser; AudioWorklet needs a separate module file that cannot be
    // inlined under a strict CSP.
    this.processor = this.context.createScriptProcessor(4096, 1, 1)
    this.processor.onaudioprocess = (event) => {
      if (!this.recording) return
      this.chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)))
    }
    this.source.connect(this.processor)
    // Keeps the node alive without making the microphone audible.
    const silence = this.context.createGain()
    silence.gain.value = 0
    this.processor.connect(silence)
    silence.connect(this.context.destination)
  }

  level(): RecorderLevel {
    if (!this.analyser) return { peak: 0, dbfs: -100 }
    const buffer = new Float32Array(this.analyser.fftSize)
    this.analyser.getFloatTimeDomainData(buffer)

    let peak = 0
    let sum = 0
    for (let i = 0; i < buffer.length; i++) {
      const value = Math.abs(buffer[i])
      if (value > peak) peak = value
      sum += buffer[i] * buffer[i]
    }
    const rms = Math.sqrt(sum / buffer.length)
    return { peak, dbfs: rms > 1e-8 ? 20 * Math.log10(rms) : -100 }
  }

  start(): void {
    this.chunks = []
    this.recording = true
  }

  /** Seconds captured since the last start or flush. */
  get captured(): number {
    return this.chunks.reduce((sum, chunk) => sum + chunk.length, 0) / this.sampleRate
  }

  /** Stops and returns a 16 kHz mono WAV. */
  stop(): Blob {
    this.recording = false
    return this.drain()
  }

  /**
   * Returns everything captured so far and starts a fresh segment without
   * closing the microphone.
   *
   * This is what makes open-mic sessions possible: the mic stays open for
   * minutes while the page hands the server one reviewable clip at a time,
   * instead of accumulating one enormous buffer that is lost if the tab dies.
   *
   * `overlapSeconds` carries the tail of this segment into the next one, so a
   * word spoken across a cut survives whole in the following segment instead
   * of being chopped in half and lost from both.
   */
  flush(overlapSeconds = 0): Blob {
    return this.drain(overlapSeconds)
  }

  private drain(overlapSeconds = 0): Blob {
    const captured = concat(this.chunks)

    const overlap = Math.min(
      Math.round(overlapSeconds * this.sampleRate),
      captured.length,
    )
    this.chunks = overlap > 0 ? [captured.slice(captured.length - overlap)] : []

    const resampled = resample(captured, this.sampleRate, TARGET_SAMPLE_RATE)
    return encodeWav(resampled, TARGET_SAMPLE_RATE)
  }

  cancel(): void {
    this.recording = false
    this.chunks = []
  }

  close(): void {
    this.recording = false
    this.chunks = []
    this.processor?.disconnect()
    this.source?.disconnect()
    this.analyser?.disconnect()
    this.stream?.getTracks().forEach((track) => track.stop())
    void this.context?.close()
    this.processor = null
    this.source = null
    this.analyser = null
    this.stream = null
    this.context = null
  }
}

function concat(chunks: Float32Array[]): Float32Array {
  const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0)
  const out = new Float32Array(total)
  let offset = 0
  for (const chunk of chunks) {
    out.set(chunk, offset)
    offset += chunk.length
  }
  return out
}

/** Linear interpolation. Adequate for speech at these rates. */
function resample(input: Float32Array, from: number, to: number): Float32Array {
  if (from === to || input.length === 0) return input

  const ratio = from / to
  const length = Math.floor(input.length / ratio)
  const out = new Float32Array(length)

  for (let i = 0; i < length; i++) {
    const position = i * ratio
    const index = Math.floor(position)
    const fraction = position - index
    const next = Math.min(index + 1, input.length - 1)
    out[i] = input[index] * (1 - fraction) + input[next] * fraction
  }
  return out
}

function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)

  const writeText = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i))
  }

  writeText(0, 'RIFF')
  view.setUint32(4, 36 + samples.length * 2, true)
  writeText(8, 'WAVE')
  writeText(12, 'fmt ')
  view.setUint32(16, 16, true) // PCM chunk size
  view.setUint16(20, 1, true) // format: PCM
  view.setUint16(22, 1, true) // channels
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true) // byte rate
  view.setUint16(32, 2, true) // block align
  view.setUint16(34, 16, true) // bits per sample
  writeText(36, 'data')
  view.setUint32(40, samples.length * 2, true)

  let offset = 44
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(offset, clamped * 0x7fff, true)
    offset += 2
  }

  return new Blob([buffer], { type: 'audio/wav' })
}
