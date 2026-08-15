"""Room reverberation via a precomputed impulse-response bank.

``audiomentations.RoomSimulator`` ray-traces a fresh room on every call, which
measured at **717 ms per augmentation** here -- roughly 60x the cost of
everything else in the pipeline combined, and enough to turn a dataset build
into a multi-hour job.

Reverb is a linear time-invariant process, so simulating the room once and
convolving with the resulting impulse response gives the same result. A bank of
varied rooms is generated once, cached to disk, and reused; applying one is an
FFT convolution costing about a millisecond.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import fftconvolve

from utils.logger import get_logger

logger = get_logger("data_gen.reverb")

DEFAULT_BANK_SIZE = 24
CACHE_NAME = "rir_bank.npz"


class ReverbBank:
    """A cached collection of room impulse responses."""

    def __init__(self, cache_dir: str | Path = "data/noise",
                 sample_rate: int = 16000, size: int = DEFAULT_BANK_SIZE,
                 seed: int = 0):
        self.cache_path = Path(cache_dir) / CACHE_NAME
        self.sample_rate = sample_rate
        self.size = size
        self.seed = seed
        self._responses: Optional[list[np.ndarray]] = None

    # -- construction ------------------------------------------------------

    def _build(self) -> list[np.ndarray]:
        """Try real room simulation; fall back to synthetic decays."""
        responses = self._simulate_rooms()
        if len(responses) < self.size // 2:
            logger.info("Filling the reverb bank with synthetic impulse responses")
            responses.extend(self._synthetic(self.size - len(responses)))
        return responses

    def _simulate_rooms(self) -> list[np.ndarray]:
        """Recover impulse responses by running a dirac through the simulator.

        Done once, at build time, rather than once per augmented sample.
        """
        try:
            import audiomentations as am
        except ImportError:
            return []

        rng = np.random.default_rng(self.seed)
        length = self.sample_rate  # 1 s is longer than any room we simulate
        dirac = np.zeros(length, dtype=np.float32)
        dirac[0] = 1.0

        responses: list[np.ndarray] = []
        for index in range(self.size):
            try:
                simulator = am.RoomSimulator(
                    min_absorption_value=0.05 + 0.25 * rng.random(),
                    max_absorption_value=0.35 + 0.3 * rng.random(),
                    p=1.0,
                )
                response = simulator(samples=dirac, sample_rate=self.sample_rate)
                response = np.asarray(response, dtype=np.float32)
                response = self._trim(response)
                if response.size > 8 and np.isfinite(response).all():
                    responses.append(response)
            except Exception as exc:
                logger.debug("Room %d failed: %s", index, exc)
                break

        if responses:
            logger.info("Simulated %d room impulse responses", len(responses))
        return responses

    def _synthetic(self, count: int) -> list[np.ndarray]:
        """Exponentially decaying noise -- a serviceable stand-in for a room."""
        rng = np.random.default_rng(self.seed + 1)
        responses = []

        for _ in range(count):
            rt60 = float(rng.uniform(0.12, 0.65))
            length = int(rt60 * self.sample_rate)
            t = np.arange(length) / self.sample_rate

            decay = np.exp(-6.9 * t / rt60)
            noise = rng.normal(0, 1, length).astype(np.float32)

            response = (noise * decay).astype(np.float32)
            # Direct path dominates; early reflections start a few ms in.
            response[0] = 1.0
            delay = int(rng.uniform(0.002, 0.012) * self.sample_rate)
            response[1:delay] *= 0.05

            responses.append(self._trim(response))
        return responses

    @staticmethod
    def _trim(response: np.ndarray, floor_db: float = -60.0) -> np.ndarray:
        """Drop the inaudible tail and normalise to unit peak."""
        peak = float(np.abs(response).max())
        if peak <= 1e-9:
            return response
        response = response / peak

        threshold = 10 ** (floor_db / 20)
        significant = np.where(np.abs(response) > threshold)[0]
        if significant.size:
            response = response[: significant[-1] + 1]
        return response.astype(np.float32)

    # -- access ------------------------------------------------------------

    def responses(self) -> list[np.ndarray]:
        if self._responses is not None:
            return self._responses

        if self.cache_path.exists():
            try:
                with np.load(self.cache_path) as data:
                    self._responses = [data[key] for key in sorted(data.files)]
                logger.info("Loaded %d cached impulse responses", len(self._responses))
                return self._responses
            except Exception as exc:
                logger.warning("Could not read the reverb cache: %s", exc)

        self._responses = self._build()
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self.cache_path,
                **{f"rir_{i:03d}": r for i, r in enumerate(self._responses)},
            )
        except OSError as exc:
            logger.warning("Could not cache the reverb bank: %s", exc)

        return self._responses

    def apply(self, audio: np.ndarray, rng: np.random.Generator,
              wet: Optional[float] = None) -> np.ndarray:
        """Convolve with a random room, keeping the original length and level."""
        bank = self.responses()
        if not bank:
            return audio

        response = bank[rng.integers(len(bank))]
        wet = float(rng.uniform(0.25, 0.9)) if wet is None else wet

        reverberant = fftconvolve(audio, response)[: len(audio)]

        peak = float(np.abs(reverberant).max())
        if peak > 1e-9:
            reverberant = reverberant * (float(np.abs(audio).max()) / peak)

        mixed = (1.0 - wet) * audio + wet * reverberant
        return np.clip(mixed, -1.0, 1.0).astype(np.float32)
