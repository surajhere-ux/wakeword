"""Choosing which 1.5 seconds of a recording the model actually sees.

The model takes a fixed 1.5 s window. Every real recording is longer than
that -- auto-captured clips are 3.5 s, open-mic segments are several seconds --
and until now the dataset builder simply took ``audio[:n_samples]`` and threw
the rest away. That is wrong in two different directions:

**For positives it can invert the label.** A clip labelled ``wake_word`` whose
word happens to fall after the first 1.5 s becomes a positive training sample
containing no wake word. The model is then explicitly taught that ordinary room
noise is the wake word -- the same failure that made it fire on music. Measured
on the existing 290 clips, 11% of positives scored below 0.75 on their first
1.5 s while 94% do on their best window. In a 6 s open-mic segment, where the
word is anywhere, only about a quarter of clips would survive the crop.

**For negatives it discards most of the data.** Recorded negatives have a
median duration of 3.5 s, so roughly 57% of the audio was never used. That
audio is the scarcest and most valuable material there is: real background from
the actual room.

So windows are chosen per label, not by truncation:

* A **negative** contributes *every* window across the whole clip. Nothing in it
  is the wake word, so every window is a valid negative by construction.
* A **positive** contributes one window, positioned on the wake word.

Positioning is the interesting part. Voice activity detection is the obvious
tool and the wrong one here: VAD keys on speech-like energy, so over music it
marks the music, and in a clip containing several utterances it cannot say
which one is the wake word. The detector already in the project can, so the
model locates its own training data, and falls back to energy only when it has
no opinion -- with the fallback recorded rather than hidden.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from utils.logger import get_logger

logger = get_logger("data_generator.windowing")

#: Below this the model has not found the wake word anywhere in the clip.
#: Either the clip does not contain it or the model cannot hear it; guessing
#: silently would be how a mislabelled clip poisons a training run.
CONFIDENT_ENOUGH = 0.30

#: How far apart candidate windows are placed, in seconds. 0.4 s is fine enough
#: to land on a word that lasts about half a second, and coarse enough that a
#: 6 s clip costs 12 forward passes rather than 60.
SEARCH_HOP_S = 0.4

#: Overlap between negative windows. Half a window means a sound straddling a
#: boundary is still whole in one of them.
NEGATIVE_OVERLAP = 0.5


def negative_windows(
    n_audio: int, n_samples: int, max_windows: int = 8
) -> list[int]:
    """Start offsets tiling a clip, for audio that is negative throughout.

    Always returns at least one offset, so a clip shorter than the window is
    still used (it gets zero-padded downstream, exactly as before).
    """
    if n_audio <= n_samples:
        return [0]

    hop = max(1, int(n_samples * (1.0 - NEGATIVE_OVERLAP)))
    offsets = list(range(0, n_audio - n_samples + 1, hop))

    # Always include the tail, or the last fraction of a second is never seen.
    tail = n_audio - n_samples
    if offsets[-1] != tail:
        offsets.append(tail)

    if len(offsets) > max_windows:
        # Spread the cap evenly rather than taking the first N, which would
        # bias every clip towards its opening seconds.
        picks = np.linspace(0, len(offsets) - 1, max_windows).round().astype(int)
        offsets = [offsets[i] for i in dict.fromkeys(picks)]

    return offsets


def energy_offset(audio: np.ndarray, n_samples: int) -> int:
    """The loudest window, as a fallback when no model can be consulted.

    Cheap and assumption-free: no speech model, no VAD, no threshold to tune.
    It is right often enough for a first training run on a brand-new wake word,
    and once a model exists the model does better.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) <= n_samples:
        return 0

    # Sliding window energy via a cumulative sum: exact, and O(n).
    energy = np.cumsum(np.concatenate([[0.0], audio.astype(np.float64) ** 2]))
    window_energy = energy[n_samples:] - energy[:-n_samples]
    return int(np.argmax(window_energy))


class WakeWordLocator:
    """Finds where in a recording the wake word is, using the current model.

    Loading is lazy and failure is not fatal: with no model (a brand-new wake
    word, or a first run) every call falls back to :func:`energy_offset`, and
    says so.
    """

    def __init__(self, model_path: str | Path, spec: dict, sample_rate: int = 16000):
        self.model_path = Path(model_path)
        self.spec = spec
        self.sr = sample_rate
        self.n_samples = int(spec.get("n_samples") or 0) or None
        self._session = None
        self._frontend = None
        self._input_name = None
        self._unavailable_reason: Optional[str] = None

    # -- lazy loading ------------------------------------------------------

    @property
    def available(self) -> bool:
        if self._session is not None:
            return True
        if self._unavailable_reason is not None:
            return False
        return self._load()

    def _load(self) -> bool:
        if not self.model_path.exists():
            self._unavailable_reason = f"no model at {self.model_path}"
            return False
        try:
            import onnxruntime as ort

            from utils.audio_utils import Frontend

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self._frontend = Frontend(self.spec)
            self.n_samples = self._frontend.n_samples
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            self._unavailable_reason = str(exc)
            logger.warning("Wake word locator unavailable: %s", exc)
            return False
        return True

    @property
    def unavailable_reason(self) -> Optional[str]:
        self.available  # trigger the load attempt
        return self._unavailable_reason

    # -- locating ----------------------------------------------------------

    def locate(self, audio: np.ndarray) -> dict:
        """Where the wake word is.

        Returns ``{offset, score, source}`` where ``source`` is ``"model"``,
        ``"energy"`` (the model had no opinion) or ``"short"`` (the clip is not
        longer than one window, so there is nothing to choose).
        """
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        n_samples = self.n_samples or len(audio)

        if len(audio) <= n_samples:
            return {"offset": 0, "score": None, "source": "short"}

        if not self.available:
            return {
                "offset": energy_offset(audio, n_samples),
                "score": None,
                "source": "energy",
            }

        hop = max(1, int(SEARCH_HOP_S * self.sr))
        offsets = list(range(0, len(audio) - n_samples + 1, hop))
        tail = len(audio) - n_samples
        if offsets[-1] != tail:
            offsets.append(tail)

        scores = [self._score(audio[o:o + n_samples]) for o in offsets]
        best = int(np.argmax(scores))
        peak = float(scores[best])

        if peak < CONFIDENT_ENOUGH:
            # The model cannot find the wake word anywhere in this clip. Do not
            # pretend: fall back, and record that this is a guess so the build
            # can report it and the reviewer can check it.
            return {
                "offset": energy_offset(audio, n_samples),
                "score": round(peak, 4),
                "source": "energy",
            }

        return {"offset": offsets[best], "score": round(peak, 4), "source": "model"}

    def _score(self, window: np.ndarray) -> float:
        features = self._frontend.model_input(window)[np.newaxis, ...]
        output = self._session.run(None, {self._input_name: features})[0]
        return float(np.asarray(output).ravel()[0])

    # -- batch -------------------------------------------------------------

    def locate_clips(self, repo, clips: Sequence[dict], ctx=None) -> dict:
        """Locate and cache the wake word in every clip that needs it."""
        import soundfile as sf

        located = {"model": 0, "energy": 0, "short": 0, "unreadable": 0}

        for index, clip in enumerate(clips):
            path = repo.resolve_path(clip["audio_path"])
            if not path.exists():
                located["unreadable"] += 1
                continue
            try:
                audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != self.sr:
                    located["unreadable"] += 1
                    continue
            except Exception as exc:
                logger.warning("Could not read %s: %s", path.name, exc)
                located["unreadable"] += 1
                continue

            result = self.locate(audio)
            repo.set_window(
                clip["clip_id"],
                offset_s=result["offset"] / self.sr,
                score=result["score"],
                source=result["source"],
            )
            located[result["source"]] += 1

            if ctx and index % 25 == 0:
                ctx.progress(
                    (index + 1) / max(len(clips), 1), "locating",
                    f"Locating the wake word: {index + 1}/{len(clips)}",
                )

        return located
