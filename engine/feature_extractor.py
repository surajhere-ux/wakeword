"""Streaming feature extraction.

The previous implementation recomputed all 151 mel frames from scratch on
every 80 ms chunk, even though only 8 frames were new -- roughly 19x redundant
STFT work, and the single largest CPU cost in the detector.

This version keeps a rolling *mel* buffer alongside the audio buffer and
computes only the frames that are actually new. Because the v2 front-end uses
``center=False``, every frame is a pure function of an absolute audio position,
so the incremental result is bit-identical to computing the whole window
offline. ``tests/test_feature_parity.py`` asserts exactly that.

Normalization (PCEN) is still applied across the full window on each call --
it is a cheap IIR pass over 151x80 values, and doing it window-wise means the
detector sees precisely what the trainer saw.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from utils.audio_utils import Frontend, frontend_from_config, load_config, rms_dbfs


class StreamingFeatureExtractor:
    """Rolling audio + mel buffers that match the offline front-end exactly."""

    def __init__(self, config_path: str = "config.yaml", spec: Optional[dict] = None):
        if spec is None:
            spec = frontend_from_config(load_config(config_path))

        self.frontend = Frontend(spec)
        self.spec = self.frontend.spec

        self.sr = self.frontend.sr
        self.n_mels = self.frontend.n_mels
        self.hop_length = self.frontend.hop_length
        self.n_fft = self.frontend.n_fft
        self.n_frames = self.frontend.n_frames
        self.n_samples = self.frontend.n_samples

        # `center=True` frames depend on reflection padding at the window edges,
        # which changes as the window slides -- incremental updates are only
        # exact for the uncentred front-end.
        self._incremental = not self.frontend.center

        self._audio = np.zeros(self.n_samples, dtype=np.float32)
        self._mel = np.zeros((self.n_mels, self.n_frames), dtype=np.float32)
        # Samples not yet consumed. The analysis window only ever advances in
        # whole hops, otherwise the audio ring and the mel ring drift apart.
        self._stage = np.zeros(0, dtype=np.float32)
        self._samples_received = 0
        self._last_rms_dbfs = -120.0
        self._lock = threading.RLock()

    # -- input -------------------------------------------------------------

    def push_audio(self, chunk: np.ndarray) -> None:
        """Feed mono float32 audio. Any chunk size is accepted."""
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = len(chunk)
        if n == 0:
            return

        with self._lock:
            self._samples_received += n
            self._last_rms_dbfs = rms_dbfs(chunk)

            if not self._incremental:
                self._shift_audio(chunk)
                return

            self._stage = (
                np.concatenate((self._stage, chunk)) if self._stage.size else chunk.copy()
            )

            # Consume only whole hops; the remainder waits for the next chunk.
            m = (len(self._stage) // self.hop_length) * self.hop_length
            if m == 0:
                return

            ready, self._stage = self._stage[:m], self._stage[m:].copy()
            self._shift_audio(ready)
            self._advance_mel(m // self.hop_length)

    def _shift_audio(self, samples: np.ndarray) -> None:
        m = len(samples)
        if m >= self.n_samples:
            self._audio[:] = samples[-self.n_samples:]
        else:
            self._audio[:-m] = self._audio[m:]
            self._audio[-m:] = samples

    def _advance_mel(self, k: int) -> None:
        """Compute exactly the ``k`` mel frames unlocked by the new audio."""
        if k <= 0:
            return
        if k >= self.n_frames:
            self._mel[:] = self.frontend.mel(self._audio)[:, -self.n_frames:]
            return

        # The k newest frames end at the buffer end, stepping back one hop each.
        start = self.n_samples - self.n_fft - (k - 1) * self.hop_length
        new_frames = self.frontend.mel(self._audio[start:])[:, -k:]

        self._mel[:, :-k] = self._mel[:, k:]
        self._mel[:, -k:] = new_frames

    # -- output ------------------------------------------------------------

    def get_audio_snapshot(self) -> np.ndarray:
        """The current analysis window, in chronological order."""
        with self._lock:
            return self._audio.copy()

    def get_mel(self) -> np.ndarray:
        """Un-normalized mel, shape ``(n_mels, n_frames)``."""
        with self._lock:
            if self._incremental:
                return self._mel.copy()
            return self.frontend.mel(self._audio)

    def get_features(self) -> np.ndarray:
        """Model input, shape ``(n_frames, n_mels, 1)``."""
        feats = self.frontend.normalize(self.get_mel()).T
        return self.frontend._fit_frames(feats)[..., np.newaxis]

    def get_display_mel(self, max_frames: int = 64, normalized: bool = True) -> np.ndarray:
        """Downsampled spectrogram for the UI.

        Reuses the mel already computed for inference -- the old dashboard ran
        a second full librosa pass at 10 Hz just to draw this.
        """
        mel = self.get_mel()
        view = self.frontend.normalize(mel) if normalized else mel
        step = max(1, view.shape[1] // max_frames)
        return view[:, ::step]

    # -- state -------------------------------------------------------------

    @property
    def level_dbfs(self) -> float:
        """RMS level of the most recent chunk."""
        return self._last_rms_dbfs

    @property
    def is_buffer_full(self) -> bool:
        return self._samples_received >= self.n_samples

    # Kept for the old call sites.
    is_ready = is_buffer_full

    def get_raw_mel(self) -> np.ndarray:
        """Deprecated alias for :meth:`get_mel`."""
        return self.get_mel()

    def reset(self) -> None:
        with self._lock:
            self._audio[:] = 0.0
            self._mel[:] = 0.0
            self._stage = np.zeros(0, dtype=np.float32)
            self._samples_received = 0
            self._last_rms_dbfs = -120.0
