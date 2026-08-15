"""Energy and voice-activity gating.

Two jobs:

1. **Correctness.** The old detector ran the model on pure silence and pure
   noise, which is where most false accepts came from. ``min_rms_dbfs`` existed
   in the config but nothing read it.
2. **CPU.** A room is quiet most of the time. Skipping inference on silence is
   the cheapest possible saving for an always-on detector.

A hangover keeps the gate open for a short while after energy drops, so the
tail of a word is never clipped.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from utils.audio_utils import rms_dbfs
from utils.logger import get_logger

logger = get_logger("engine.vad")


class VoiceGate:
    """Decides whether a frame is worth running the model on."""

    def __init__(self, config: Optional[dict] = None, sample_rate: int = 16000):
        cfg = (config or {}).get("vad", {}) if config else {}

        self.enabled: bool = bool(cfg.get("enabled", True))
        self.min_rms_dbfs: float = float(cfg.get("min_rms_dbfs", -55.0))
        self.hangover_frames: int = int(cfg.get("hangover_frames", 12))
        self.sample_rate = sample_rate

        self._hangover = 0
        self._last_level = -120.0
        self._open = False

        # Rolling noise-floor estimate, used by the adaptive threshold.
        self._noise_floor = -60.0
        self._floor_alpha = 0.02

        self._webrtc = None
        if cfg.get("use_webrtc", False):
            self._webrtc = self._init_webrtc(int(cfg.get("webrtc_aggressiveness", 2)))

    @staticmethod
    def _init_webrtc(aggressiveness: int):
        try:
            import webrtcvad
        except ImportError:
            logger.warning(
                "vad.use_webrtc is on but webrtcvad is not installed; "
                "falling back to the energy gate only"
            )
            return None
        return webrtcvad.Vad(max(0, min(3, aggressiveness)))

    # -- main API ----------------------------------------------------------

    def accept(self, chunk: np.ndarray) -> bool:
        """True if inference should run for this chunk."""
        level = rms_dbfs(chunk)
        self._last_level = level

        if level < self.min_rms_dbfs:
            # Only quiet frames update the noise-floor estimate.
            self._noise_floor += self._floor_alpha * (level - self._noise_floor)

        if not self.enabled:
            self._open = True
            return True

        active = level >= self.min_rms_dbfs
        if active and self._webrtc is not None:
            active = self._webrtc_speech(chunk)

        if active:
            self._hangover = self.hangover_frames
        elif self._hangover > 0:
            self._hangover -= 1

        self._open = active or self._hangover > 0
        return self._open

    def _webrtc_speech(self, chunk: np.ndarray) -> bool:
        """webrtcvad only accepts 10/20/30 ms frames of 16-bit PCM."""
        frame_len = int(self.sample_rate * 0.02)
        pcm = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16)
        usable = (len(pcm) // frame_len) * frame_len
        if usable == 0:
            return True
        for i in range(0, usable, frame_len):
            try:
                if self._webrtc.is_speech(pcm[i:i + frame_len].tobytes(), self.sample_rate):
                    return True
            except Exception:
                return True
        return False

    # -- state -------------------------------------------------------------

    @property
    def level_dbfs(self) -> float:
        return self._last_level

    @property
    def noise_floor_dbfs(self) -> float:
        return self._noise_floor

    @property
    def is_open(self) -> bool:
        return self._open

    def reset(self) -> None:
        self._hangover = 0
        self._open = False
        self._noise_floor = -60.0

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "open": self._open,
            "level_dbfs": round(self._last_level, 1),
            "noise_floor_dbfs": round(self._noise_floor, 1),
            "min_rms_dbfs": self.min_rms_dbfs,
        }
