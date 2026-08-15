# Pepper

An always-on wake word detector you train on your own voice, with a web
interface that covers the whole cycle: test it, record more data, review it,
retrain, and share data collection with other people.

```
python main.py ui
```

Then open <http://localhost:8765>. Everything below is also reachable from
there — the command line is for headless deployment and scripting.

**The microphone does not switch on by itself.** Press *Start listening* on the
Listen page, or pass `--listen`. Opening a window should not open your mic, and
recording or training while the detector holds the microphone fails in
confusing ways.

---

## How it works

```
microphone ─► silence gate ─► rolling mel + PCEN ─► ONNX model ─► smoothing ─► trigger
   80 ms         skips           only the 8 new        ~3 MB         EMA         rising
   frames        quiet air       frames per chunk                                edge
```

- **16 kHz mono**, 80 ms frames, 12.5 inferences per second.
- **PCEN** (per-channel energy normalization) instead of raw log-mel dB. PCEN
  divides out a running estimate of the background level, which is what lets
  the detector keep working when music is playing.
- **ONNX Runtime on one CPU thread.** The model is small enough that a GPU is
  no faster — 0.73 ms per frame on CUDA against 0.75 ms on one CPU thread. GPU
  is used for *training*, where it saves hours. See [GPU](#gpu).

Cost of running it, measured at the real frame cadence on a 20-core machine
(`python main.py bench --compare`):

| | % of one core | % of machine |
|---|---|---|
| Original configuration | 400–1200% | 20–60% |
| Now, on the CPU | 6–16% | 0.3–0.8% |
| Now, on CUDA | 6% | 0.3% |

Between 30x and 60x less, depending on what else the machine is doing.

Almost all of it was ONNX Runtime's default thread pool, which spin-waits
across every core during the 80 ms gap between inferences. That is also why the
"before" figure is a wide range: spin-wait time is whatever CPU is going spare,
so it measures *higher* on an idle machine, not lower. The "now" figures are
stable because nothing is spinning.

---

## The screens

| Screen | What it is for |
|---|---|
| **Listen** | Live score, spectrogram, start/stop, sensitivity, and thumbs up/down on each detection (which labels the clip that caused it). |
| **Record** | **Open mic** (leave it running, judge afterwards) and guided prompt sessions. Works on a phone. |
| **Review data** | Every clip — yours, and any imported from other people. Browse, or work by **session**. Keyboard review: `space` plays, `1`–`4` label, `←`/`→` move, `u` undoes. |
| **Train** | Build the dataset, train, and measure. Name each run. Live loss and AUC charts; everything is cancellable. |
| **Models** | Every training run is kept as a version. Compare, activate, roll back, and **download** any of them as a ZIP that runs elsewhere. |
| **Share** | Export your data, import someone else's, and build the collector app to send them. |
| **Settings** | Wake word, thresholds, silence gate, device, webhook, resets. |

---

## Getting a friend to record for you

They record and label; you import and train. They never need to install
Python, own a GPU, or understand any of this.

1. **Share → Build collector app.** You get a single file.
2. Send it to them. They double-click it; a window shows a QR code.
3. They scan it with their phone on the same Wi-Fi and work through the
   prompts.
4. They press **Export** and send you the `.pepperpack` file it makes.
5. You drag that file onto the import box on your Share page.

Their clips arrive marked *unreviewed*, with their label kept as a note, so
confirming is quick but you stay in control of the training data. Clips you
already have are recognised by their audio content and skipped, so importing
the same pack twice does nothing.

> **Phone microphones need HTTPS.** Chrome and Safari refuse microphone access
> on a plain `http://192.168.x.x` address — not with an error, they just do not
> offer it. The collector generates a certificate on first run and serves
> HTTPS; the phone shows a one-time "not private" warning to click through.
> For your own machine, turn on HTTPS under Share.

### The pack format

A `.pepperpack` is an ordinary ZIP, so it survives email, chat, and USB
sticks, and can be opened by hand:

```
manifest.json    schema version, wake word, contributor, sessions,
                 per-clip SHA-256
clips/*.wav      16 kHz mono PCM_16
labels.csv       clip_id, label, tags, prompt, session, duration, notes
```

Sessions come across too, namespaced by contributor, so two friends who both
recorded "music" stay separate.

---

## Sessions

Every sitting at the microphone is a **session**, so a stretch of recording can
be judged as one thing instead of sixty unrelated clips.

**Open mic** is the mode that matters. It records continuously and cuts the
stream into clips, uploading each as it goes — so a session that ends with a
closed laptop still keeps everything up to that point, and memory use stays
flat however long you run it. Afterwards, one button labels the whole session.

Segments are 6 s for background sessions and 3 s when you will be *saying* the
wake word, with a 1 s overlap carried between them so a word spoken across a
cut survives whole in the next segment. See [which 1.5
seconds](#which-15-seconds) for why the length matters.

That turns the most useful recording you can make into a two-step job: leave
the mic open with music playing for ten minutes, then press *All of it is
background*. Guided sessions, live auto-captures, and each imported pack are
sessions too, so a friend's contribution stays identifiable and can be
relabelled or discarded in one action.

---

## Which 1.5 seconds

The model takes a fixed **1.5 s window**, and every real recording is longer
than that — auto-captured clips are 3.5 s, open-mic segments are 3–6 s. So one
part of each recording has to be chosen, and the choice is not cosmetic.

Cropping to the start, which is what the builder used to do, is wrong twice
over:

- **A positive can be inverted.** If the wake word arrives after the first
  1.5 s, the training sample contains no wake word — and the model is taught
  that ordinary room noise *is* the wake word. Measured on the 290 recorded
  positives here, 49 of them (17%) had the word outside the opening crop.
- **Most negative audio was discarded.** Recorded negatives have a median
  duration of 3.5 s, so roughly 57% of the most valuable material there is —
  real audio from the actual room — was never used.

Both are handled by label, in `data_generator/windowing.py`:

| Label | Windows | Why |
|---|---|---|
| `hard_negative`, `background` | **every** window across the clip, 50% overlapping | nothing in it is the wake word, so every window is a valid negative. Turned 710 clips into 2,845 windows |
| `wake_word` | **one**, positioned on the word | the rest of the clip is not the wake word |

Positioning uses the **current detector**, not voice activity detection. VAD is
the obvious tool and the wrong one here: it keys on speech-like energy, so over
music it marks the music, and in a clip with several utterances it cannot say
which one is the wake word. The detector can — and where it has no opinion
(peak below 0.30) it falls back to the loudest region and **records that it
guessed**, so the Review page can surface those clips instead of hiding a bad
crop inside a training run. With no model at all — a brand-new wake word — every
clip uses the energy fallback, and re-running the build after the first
training round improves them.

Offsets are cached on the clip, shown on the waveform in Review, and draggable
if the model got one wrong.

---

## Taking a model elsewhere

**Models → Download** produces a ZIP that depends on nothing from this project:

```
model.onnx             the network
model.frontend.json    how to turn audio into its input
detect.py              a working microphone detector, and the reference
utils/, engine/        the real feature extraction code, copied verbatim
manifest.json          threshold, metrics, provenance
```

```
pip install -r requirements.txt
python detect.py                       # listen on the microphone
python detect.py --webhook http://...  # POST JSON on each detection
python detect.py --file recording.wav  # score a file
```

The front end travels with the model on purpose. A bare `.onnx` fed a plain
log-mel spectrogram loads cleanly, runs at full speed, and **never fires** — no
error, no warning. That has already happened once in this project; the bundle
refuses to build without the spec.

---

## GPU

Training and detection use different stacks — PyTorch and ONNX Runtime — and
only training benefits from a GPU. They fail independently, which makes the
broken state confusing: PyTorch happily using CUDA while ONNX Runtime silently
runs every inference on the processor.

It is silent because ONNX Runtime's CUDA provider is a separate DLL loaded on
demand. If its dependencies are missing it logs to stderr from native code and
falls back to CPU **without raising**. Nothing in the application can tell.

The usual cause is a major-version mismatch: `onnxruntime-gpu` 1.23+ is built
for CUDA 13, 1.19–1.22 for CUDA 12, and there is no compatibility between them.
PyTorch bundles a complete CUDA runtime in `torch/lib`, so no CUDA Toolkit
install is needed — the two just have to agree on the major version.

**Settings → Performance** reports training and detection separately, names the
missing library, and can install the matching build.

| | latency per frame | CPU |
|---|---|---|
| CPU, one thread | 0.75 ms | 0.6% of the machine |
| CUDA | 0.73 ms | 0.2% of the machine |

Both are negligible against an 80 ms budget. CUDA moves the work off the
processor but keeps the GPU awake for it; on battery, prefer CPU.

---

## Labels

Four labels, each describing **what is in the clip** — not what the detector
did with it.

| Label | Meaning | Used as |
|---|---|---|
| `wake_word` | Someone says the wake word | positive |
| `hard_negative` | Speech or sound that is not the wake word | negative |
| `background` | Music, TV, room tone | negative, **and** as noise mixed into training |
| `ignore` | Clipped, empty, or unusable | excluded |

`background` doing double duty is deliberate. Those recordings become the noise
corpus that gets mixed underneath the wake word during training, which is how
the model learns to hear you *through* music rather than being deafened by it.

---

## Fixing "it triggers constantly when music plays"

In order of how much they matter:

1. **Record a Music & TV session.** Play music, stay quiet, then say the wake
   word over the top. That second part is the important one.
2. **Rebuild and retrain.** The build mixes your background recordings under
   the training samples and adds music-only clips as negatives.
3. **Measure it.** Train → *Check it in the real world* replays your clips
   through the actual detector and reports **false triggers per hour** against
   recall. Accuracy on a balanced test set tells you almost nothing here.
4. **Apply the threshold it recommends** from the Models page.
5. If it still fires occasionally, turn on **raise the threshold in noisy
   rooms** under Settings.

---

## Running it for real

Once a model is good, put it in deploy mode: no telemetry, no clip
collection, minimum CPU.

```
python main.py detect --deploy
```

Set `runtime.webhook_url` in `config.yaml` (or under Settings) to POST a JSON
payload on every detection, which is how this drives something downstream.

---

## Command line

```
python main.py ui                      # web interface (what you normally want)
python main.py ui --listen             # ... and start detecting immediately
python main.py detect --deploy         # headless, lowest CPU
python main.py generate                # synthesise speech, then build the dataset
python main.py generate --dataset-only # rebuild features from existing audio
python main.py train                   # train, evaluate, export, register
python main.py evaluate                # false accepts per hour vs recall
python main.py collector               # run the contributor recorder
python main.py build-collector         # package it as an executable
python main.py bench --compare         # measure detector CPU
```

---

## Layout

```
engine/          real-time detection: audio, features, VAD, capture, events
model/           architecture, training, export, evaluation, version registry
data_generator/  synthesis, augmentation, noise corpus, reverb, dataset build
data_store/      one SQLite repository for every clip
sharing/         pack export/import, collector app, executable builder
dashboard/       Flask API + the built interface
ui/              React source (build with `npm install && npm run build`)
jobs/            background job runner with progress and cancellation
tools/           bench_cpu.py, bench_build.py, stt_labeler.py
```

`config.yaml` is the single source of truth, and every key in it is read by
something.

---

## Development

```
cd ui && npm install && npm run dev      # UI on :5173, proxying the API
python main.py ui                        # API on :8765; the mic stays closed
pytest tests/ -q
```

`tests/test_feature_parity.py` asserts that the streaming front-end and the
offline one produce identical features. If that test fails, the model is being
trained on one distribution and run on another, and accuracy will quietly
collapse — fix it before anything else.

Two other tests guard failures that are invisible at runtime rather than loud:
`test_idle_telemetry_carries_the_full_status_shape` (a partial status payload
once took the entire interface down when you pressed Stop) and
`test_cuda_provider_loads_without_importing_torch` (GPU inference that only
worked because something else in the process had already loaded cuDNN).
