"""Audio augmentation.

The important change here is real background noise. The previous pipeline only
ever added Gaussian noise, so a room with music in it looked like nothing the
model had seen. Mixing genuine music/TV/room recordings under the training
samples -- and emitting noise-only clips as negatives -- is the single largest
lever on the "it triggers constantly when music plays" failure.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from data_generator.noise_corpus import NoiseCorpus
from data_generator.reverb import ReverbBank
from utils.audio_utils import load_config
from utils.logger import get_logger

logger = get_logger("data_gen.augment")

try:
    import audiomentations as am

    HAS_AUDIOMENTATIONS = True
except ImportError:  # pragma: no cover
    HAS_AUDIOMENTATIONS = False
    logger.warning("audiomentations not installed — using the built-in augmenter")


class AudioAugmentor:
    """Applies realistic distortions to a training sample."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[dict] = None,
                 noise: Optional[NoiseCorpus] = None, seed: Optional[int] = None):
        self.config = config or load_config(config_path)
        self.sr = self.config["audio"]["sample_rate"]

        gen_cfg = self.config["data_generation"]
        self.augmentations_per_sample = gen_cfg["augmentations_per_sample"]
        self.pitch_range = gen_cfg["pitch_shift_range"]
        self.speed_range = gen_cfg["speed_range"]
        self.gain_range = gen_cfg["gain_range"]

        bg_cfg = gen_cfg.get("background_noise", {})
        self.background_enabled = bool(bg_cfg.get("enabled", True))
        self.bg_snr_range = tuple(bg_cfg.get("snr_range", [0, 25]))
        self.p_positive = float(bg_cfg.get("p_positive", 0.7))
        self.p_negative = float(bg_cfg.get("p_negative", 0.5))

        self.noise = noise or NoiseCorpus(
            bg_cfg.get("noise_dir", "data/noise"), sample_rate=self.sr
        )
        self.reverb = ReverbBank(
            bg_cfg.get("noise_dir", "data/noise"), sample_rate=self.sr, seed=seed or 0
        )
        self.reverb_probability = float(gen_cfg.get("reverb_probability", 0.35))
        self.rng = np.random.default_rng(seed)

        if self.background_enabled and self.noise.is_empty():
            logger.warning(
                "Background-noise augmentation is on but data/noise is empty. "
                "Label some clips as 'background' or import music files, or the "
                "model will be blind to real-world noise again."
            )

        self.pipeline = self._build_pipeline(gen_cfg) if HAS_AUDIOMENTATIONS else None

    @staticmethod
    def _build_pipeline(gen_cfg: dict):
        # RoomSimulator is deliberately absent: it ray-traces a room on every
        # call (~717 ms) and dominated the whole build. Reverb is applied
        # separately from a precomputed impulse-response bank instead.
        return am.Compose([
            am.AddGaussianSNR(
                min_snr_db=gen_cfg["noise_snr_range"][0],
                max_snr_db=gen_cfg["noise_snr_range"][1], p=0.5,
            ),
            am.TimeStretch(
                min_rate=gen_cfg["speed_range"][0],
                max_rate=gen_cfg["speed_range"][1], p=0.3, leave_length_unchanged=True,
            ),
            am.PitchShift(
                min_semitones=gen_cfg["pitch_shift_range"][0],
                max_semitones=gen_cfg["pitch_shift_range"][1], p=0.3,
            ),
            am.Gain(
                min_gain_db=gen_cfg["gain_range"][0],
                max_gain_db=gen_cfg["gain_range"][1], p=0.5,
            ),
            am.BandPassFilter(min_center_freq=200, max_center_freq=4000, p=0.15),
            am.ClippingDistortion(max_percentile_threshold=10, p=0.1),
        ])

    # -- augmentation ------------------------------------------------------

    def augment_sample(self, audio: np.ndarray, is_positive: bool = True) -> np.ndarray:
        """One augmented variant of ``audio``."""
        audio = np.asarray(audio, dtype=np.float32)

        if self.pipeline is not None:
            try:
                audio = self.pipeline(samples=audio, sample_rate=self.sr)
            except Exception:
                audio = self._manual_augment(audio)
        else:
            audio = self._manual_augment(audio)

        # Room acoustics, from the cached impulse-response bank. This is what
        # teaches the model to recognise the wake word from across a room.
        if self.rng.random() < self.reverb_probability:
            audio = self.reverb.apply(audio, self.rng)

        if self.background_enabled and not self.noise.is_empty():
            probability = self.p_positive if is_positive else self.p_negative
            if self.rng.random() < probability:
                snr = float(self.rng.uniform(*self.bg_snr_range))
                audio = self.noise.mix(audio, snr, self.rng)

        return np.clip(audio, -1.0, 1.0).astype(np.float32)

    def _manual_augment(self, audio: np.ndarray) -> np.ndarray:
        out = audio.copy()

        if self.rng.random() < 0.5:
            out *= 10 ** (self.rng.uniform(*self.gain_range) / 20)

        if self.rng.random() < 0.6:
            out += self.rng.normal(0, self.rng.uniform(0.002, 0.02), len(out)).astype(np.float32)

        if self.rng.random() < 0.4:
            shift = int(self.rng.integers(-int(self.sr * 0.1), int(self.sr * 0.1)))
            out = np.roll(out, shift)
            if shift > 0:
                out[:shift] = 0
            elif shift < 0:
                out[shift:] = 0

        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def generate_augmented_batch(self, audio: np.ndarray, n: Optional[int] = None,
                                 is_positive: bool = True) -> list:
        n = self.augmentations_per_sample if n is None else n
        return [self.augment_sample(audio, is_positive) for _ in range(n)]

    # -- noise-only negatives ---------------------------------------------

    def noise_only_samples(self, count: int, n_samples: int) -> list:
        """Pure background clips, labelled negative.

        Teaches the model that music on its own is never the wake word --
        the complement of mixing noise *under* positives.
        """
        if self.noise.is_empty() or count <= 0:
            return []

        out = []
        for _ in range(count):
            segment = self.noise.random_segment(n_samples, self.rng)
            if segment is None:
                break
            gain = 10 ** (self.rng.uniform(-10, 3) / 20)
            out.append(np.clip(segment * gain, -1.0, 1.0).astype(np.float32))
        return out
