# Pepper

An always-on wake word detector you train on your own voice, with a web
interface that covers the whole cycle: test it, record more data, review it,
retrain, and share data collection with other people.

```
python main.py ui
```

Then open <http://localhost:8765>. Everything below is also reachable from
there — the command line is for headless deployment and scripting.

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
- **ONNX Runtime on one CPU thread.** The model is small; a GPU adds launch
  latency and keeps itself awake for no gain. GPU is used for *training*.

Cost of running it, measured at the real frame cadence on a 20-core machine
(`python main.py bench --compare`):

| | % of one core | % of machine |
|---|---|---|
| Original configuration | 1214% | 60.7% |
| Now | 14.9% | 0.75% |

The difference is mostly ONNX Runtime's default thread pool, which spin-waits
across every core during the 80 ms gap between inferences.

---

## The screens

| Screen | What it is for |
|---|---|
| **Listen** | Live score, spectrogram, start/stop, sensitivity, and thumbs up/down on each detection (which labels the clip that caused it). |
| **Record** | Guided prompt sessions. Works on a phone. The *Music & TV* session is the one that fixes music-triggered false alarms. |
| **Review data** | Every clip — yours, and any imported from other people. Keyboard review: `space` plays, `1`–`4` label, `←`/`→` move, `u` undoes. |
| **Train** | Build the dataset, train, and measure. Live loss and AUC charts; everything is cancellable. |
| **Models** | Every training run is kept as a version. Compare them, activate one, roll back if a new one is worse. |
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
manifest.json    schema version, wake word, contributor, per-clip SHA-256
clips/*.wav      16 kHz mono PCM_16
labels.csv       clip_id, label, tags, prompt, duration, notes
```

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
python main.py ui --no-listen            # API on :8765 without opening the mic
pytest tests/ -q
```

`tests/test_feature_parity.py` asserts that the streaming front-end and the
offline one produce identical features. If that test fails, the model is being
trained on one distribution and run on another, and accuracy will quietly
collapse — fix it before anything else.
