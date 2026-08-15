"""Package a trained model so it can be used somewhere else.

An ``.onnx`` file on its own is not a wake word detector. It is a function from
a 151x80 array to a number, and it only means anything if the caller builds
that array *exactly* the way the trainer did -- same window, same hop, same mel
filterbank, same PCEN constants. Getting any of that wrong produces a model
that loads cleanly, runs at full speed, and never fires. That failure has
already happened once in this project.

So a bundle carries the front-end with the model, and not as documentation:
the real ``utils/audio_utils.py`` and ``engine/feature_extractor.py`` are
copied in verbatim, along with a runnable ``detect.py``. The bundle behaves the
same as the detector here because it *is* the code that runs here.

The result is a single ZIP that needs numpy, scipy, librosa, onnxruntime and
sounddevice, and nothing from this repository.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Optional

from utils.logger import get_logger

logger = get_logger("model.bundle")

ROOT = Path(__file__).resolve().parent.parent

#: Copied verbatim into the bundle, keeping the package layout so the imports
#: inside them resolve unchanged.
_RUNTIME_SOURCES = (
    "utils/__init__.py",
    "utils/logger.py",
    "utils/runtime.py",
    "utils/audio_utils.py",
    "engine/feature_extractor.py",
)

_REQUIREMENTS = """\
numpy>=1.24
scipy>=1.11
librosa>=0.10
onnxruntime>=1.17
sounddevice>=0.4
soundfile>=0.12
PyYAML>=6.0
"""


def build_bundle(
    model_path: str | Path,
    output_path: str | Path,
    *,
    name: str,
    wake_word: str,
    threshold: float,
    metrics: Optional[dict] = None,
    realworld: Optional[dict] = None,
    notes: str = "",
) -> dict:
    """Write a self-contained ZIP for ``model_path``. Returns a summary."""
    model_path = Path(model_path)
    output_path = Path(output_path)

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    spec_path = model_path.with_suffix(".frontend.json")
    if not spec_path.exists():
        raise FileNotFoundError(
            f"{spec_path.name} is missing. Without the front-end spec the model "
            f"cannot be used anywhere: nothing would know whether it expects "
            f"PCEN or raw log-mel dB, and it would score zero on everything "
            f"without erroring."
        )

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "name": name,
        "wake_word": wake_word,
        "threshold": round(float(threshold), 4),
        "frontend_version": spec.get("version"),
        "normalization": spec.get("normalization"),
        "sample_rate": spec.get("sample_rate"),
        "input_shape": [spec.get("n_frames"), spec.get("n_mels"), 1],
        "metrics": metrics or {},
        "realworld": realworld or {},
        "notes": notes,
    }

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(model_path, "model.onnx")
        archive.write(spec_path, "model.frontend.json")
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("requirements.txt", _REQUIREMENTS)
        archive.writestr("detect.py", _DETECT_SCRIPT)
        archive.writestr("README.md", _readme(manifest))

        for relative in _RUNTIME_SOURCES:
            source = ROOT / relative
            if not source.exists():
                raise FileNotFoundError(f"bundle source missing: {relative}")
            archive.write(source, relative)
        archive.writestr("engine/__init__.py", "# Front-end only; the rest of the engine is not needed.\n")

    size_mb = output_path.stat().st_size / 1024 / 1024
    logger.info("Bundled %s -> %s (%.1f MB)", model_path.name, output_path.name, size_mb)
    return {
        "path": str(output_path),
        "name": output_path.name,
        "size_mb": round(size_mb, 2),
        "manifest": manifest,
    }


def _readme(manifest: dict) -> str:
    threshold = manifest["threshold"]
    realworld = manifest.get("realworld") or {}
    measured = ""
    if realworld.get("recall_at_recommended") is not None:
        measured = (
            f"\nMeasured by replaying real audio through this exact pipeline:\n"
            f"  hears the wake word   {realworld['recall_at_recommended'] * 100:.1f}% of the time\n"
            f"  fires when it should not   "
            f"{realworld.get('false_accepts_per_hour', '?')} times an hour\n"
        )

    return f"""\
# {manifest['name']}

A wake word detector for **"{manifest['wake_word']}"**.

Everything needed to run it is in this folder. Nothing from the project it was
trained in is required.

    pip install -r requirements.txt
    python detect.py

Say "{manifest['wake_word']}" and it prints a line. `--webhook URL` posts JSON
instead, which is how you wire it into something else.
{measured}

## What is in here

| file | why it matters |
|---|---|
| `model.onnx` | the network. Input `(1, {manifest['input_shape'][0]}, {manifest['input_shape'][1]}, 1)` float32, output one probability in 0..1 |
| `model.frontend.json` | how to turn audio into that input. **The model is meaningless without it** |
| `detect.py` | a working microphone detector, and the reference for calling it yourself |
| `utils/`, `engine/` | the real feature extraction code, copied verbatim from the trained project |
| `manifest.json` | threshold, metrics, provenance |

## The one thing that will break it

The front end is not a detail. This model expects
**{manifest['normalization']}** normalisation at {manifest['sample_rate']} Hz with a
{manifest['input_shape'][0]}-frame window. Feed it a plain log-mel spectrogram
instead and it will load, run, and quietly never fire -- no error, no warning,
just a detector that does nothing. `detect.py` reads `model.frontend.json` and
builds the input correctly; start from it rather than from scratch.

## Threshold

Use **{threshold}**. Lower it to catch more and fire more often on the wrong
things; raise it to be stricter. `detect.py --threshold 0.8` overrides it.

## Using it from your own code

```python
import json, numpy as np, onnxruntime as ort
from engine.feature_extractor import StreamingFeatureExtractor

spec = json.load(open("model.frontend.json"))
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
extractor = StreamingFeatureExtractor(spec=spec)

# Feed 80 ms chunks of float32 mono {manifest['sample_rate']} Hz audio, in order.
extractor.push_audio(chunk)
if extractor.is_buffer_full:
    score = session.run(None, {{"mel_input": extractor.get_features()[None, ...]}})[0].ravel()[0]
```

Chunks must arrive in order and without gaps -- the extractor keeps a rolling
window, and a jump in the audio is a jump in the features.

## CPU

Pin ONNX Runtime to one thread and turn off spin-waiting, or it will busy-wait
across every core between inferences. `detect.py` does this; the measured
difference on the machine this was trained on was 64% of the whole processor
versus 0.4%.
"""


_DETECT_SCRIPT = '''\
"""Standalone wake word detector.

Reads model.frontend.json, builds features exactly as the model was trained
with, and listens on the default microphone.

    python detect.py                      # print a line on each detection
    python detect.py --threshold 0.8      # stricter
    python detect.py --webhook http://localhost:5000/wake
    python detect.py --file recording.wav # score a file instead of the mic
"""

from __future__ import annotations

# Before numpy loads: these matrices are small, and a multi-threaded BLAS is
# several times slower on them than a single thread.
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from engine.feature_extractor import StreamingFeatureExtractor  # noqa: E402

CHUNK_MS = 80


def build_session(model_path: Path) -> ort.InferenceSession:
    """Single-threaded, no spin-wait. This is the whole CPU story."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )


class Detector:
    def __init__(self, threshold: float, smoothing: int = 4, consecutive: int = 2,
                 release: float = 0.3, refractory: float = 1.5):
        self.manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        self.spec = json.loads((HERE / "model.frontend.json").read_text(encoding="utf-8"))

        self.session = build_session(HERE / "model.onnx")
        self.input_name = self.session.get_inputs()[0].name
        self.extractor = StreamingFeatureExtractor(spec=self.spec)

        self.sr = self.spec["sample_rate"]
        self.chunk = int(self.sr * CHUNK_MS / 1000)
        self.threshold = threshold
        self.alpha = 2.0 / (smoothing + 1)
        self.consecutive = consecutive
        self.release = release
        self.refractory = refractory

        self.ema = 0.0
        self.hits = 0
        self.armed = True
        self.peak = 0.0
        self.last_fired = 0.0

    def push(self, chunk: np.ndarray):
        """Feed one chunk. Returns the peak score if this chunk triggered."""
        self.extractor.push_audio(chunk)
        if not self.extractor.is_buffer_full:
            return None

        features = self.extractor.get_features()[np.newaxis, ...]
        raw = float(np.asarray(
            self.session.run(None, {self.input_name: features})[0]
        ).ravel()[0])

        self.ema = self.alpha * raw + (1 - self.alpha) * self.ema
        self.peak = max(self.peak, self.ema)
        self.hits = self.hits + 1 if self.ema >= self.threshold else 0

        now = time.time()
        fired = None
        if (self.armed and self.hits >= self.consecutive
                and now - self.last_fired >= self.refractory):
            fired = self.peak
            self.armed = False
            self.last_fired = now
            self.hits = 0
        if not self.armed and self.ema < self.release:
            self.armed = True
            self.peak = 0.0
        return fired


def run_microphone(detector: Detector, webhook: str | None) -> None:
    import queue

    import sounddevice as sd

    frames: "queue.Queue[np.ndarray]" = queue.Queue()

    def callback(indata, _frames, _time, status):
        if status:
            print(f"audio: {status}", file=sys.stderr)
        frames.put(indata[:, 0].copy())

    phrase = detector.manifest["wake_word"]
    print(f'Listening for "{phrase}" — threshold {detector.threshold}. Ctrl+C to stop.')

    with sd.InputStream(samplerate=detector.sr, channels=1, dtype="float32",
                        blocksize=detector.chunk, callback=callback):
        while True:
            fired = detector.push(frames.get())
            if fired is None:
                continue
            print(f"{time.strftime('%H:%M:%S')}  {phrase}  ({fired:.3f})", flush=True)
            if webhook:
                _post(webhook, {"wake_word": phrase, "score": round(fired, 4),
                                "timestamp": time.time()})


def run_file(detector: Detector, path: str) -> None:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != detector.sr:
        raise SystemExit(f"{path} is {sr} Hz; this model needs {detector.sr} Hz")

    # A live stream has always been flowing, so the analysis window is already
    # full when a word arrives. Pad the front so a file is scored the same way.
    audio = np.concatenate([
        np.zeros(detector.extractor.n_samples + detector.chunk, dtype=np.float32), audio
    ])

    hits = 0
    for i in range(0, len(audio) - detector.chunk + 1, detector.chunk):
        fired = detector.push(audio[i:i + detector.chunk])
        if fired is not None:
            hits += 1
            print(f"  {i / detector.sr:7.2f}s  score {fired:.3f}")
    print(f"{hits} detection(s) in {len(audio) / detector.sr:.1f}s")


def _post(url: str, payload: dict) -> None:
    import urllib.error
    import urllib.request

    try:
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(request, timeout=2).close()
    except (urllib.error.URLError, OSError) as exc:
        print(f"webhook failed: {exc}", file=sys.stderr)


def main() -> None:
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=manifest["threshold"])
    parser.add_argument("--webhook", default=None)
    parser.add_argument("--file", default=None, help="Score a WAV instead of the microphone")
    args = parser.parse_args()

    detector = Detector(threshold=args.threshold)
    if args.file:
        run_file(detector, args.file)
        return
    try:
        run_microphone(detector, args.webhook)
    except KeyboardInterrupt:
        print("\\nStopped.")


if __name__ == "__main__":
    main()
'''
