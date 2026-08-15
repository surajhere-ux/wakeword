"""Real-world noise corpus.

The first model was trained with Gaussian noise only, so music, TV and room
ambience were entirely out of distribution -- which is exactly why it started
firing constantly once music was playing.

This module assembles a corpus of *real* noise from two sources:

* every clip labelled ``background`` in the repository (recorded in the rooms
  the detector actually runs in), and
* any audio files dropped into ``data/noise/imported/``.

The corpus is then mixed under speech during augmentation and also emitted as
noise-only negatives.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from data_store import ClipRepository
from utils.audio_utils import load_audio
from utils.logger import get_logger

logger = get_logger("data_gen.noise")

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".wma"}


class NoiseCorpus:
    """Builds and serves the background-noise pool."""

    def __init__(self, noise_dir: str | Path = "data/noise", sample_rate: int = 16000):
        self.noise_dir = Path(noise_dir)
        self.sample_rate = sample_rate
        self.from_clips_dir = self.noise_dir / "from_clips"
        self.imported_dir = self.noise_dir / "imported"
        for d in (self.from_clips_dir, self.imported_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._cache: list[np.ndarray] = []

    # -- building ----------------------------------------------------------

    def rebuild_from_repository(self, repo: ClipRepository, progress=None) -> dict:
        """Copy every ``background`` clip into the corpus."""
        clips = repo.noise_clips()
        for f in self.from_clips_dir.glob("*.wav"):
            f.unlink()

        copied = skipped = 0
        for i, clip in enumerate(clips):
            src = repo.resolve_path(clip["audio_path"])
            if not src.exists():
                skipped += 1
                continue
            shutil.copy2(src, self.from_clips_dir / f"{clip['clip_id']}.wav")
            copied += 1
            if progress and i % 20 == 0:
                progress(i + 1, len(clips))

        logger.info("Noise corpus: %d clips copied, %d missing", copied, skipped)
        return {"copied": copied, "skipped": skipped, "total_available": len(clips)}

    def add_files(self, paths: list[str | Path]) -> dict:
        """Import external audio (your own music, podcasts, TV recordings)."""
        added = failed = 0
        for path in paths:
            path = Path(path)
            if path.is_dir():
                result = self.add_files(sorted(path.rglob("*")))
                added += result["added"]
                failed += result["failed"]
                continue
            if path.suffix.lower() not in AUDIO_SUFFIXES:
                continue
            try:
                audio = load_audio(str(path), sr=self.sample_rate)
                if len(audio) < self.sample_rate * 0.5:
                    failed += 1
                    continue
                out = self.imported_dir / f"{path.stem}.wav"
                sf.write(str(out), audio, self.sample_rate, subtype="PCM_16")
                added += 1
            except Exception as exc:
                logger.warning("Could not import %s: %s", path.name, exc)
                failed += 1
        return {"added": added, "failed": failed}

    # -- serving -----------------------------------------------------------

    @property
    def files(self) -> list[Path]:
        return sorted(self.from_clips_dir.glob("*.wav")) + sorted(
            self.imported_dir.glob("*.wav")
        )

    def is_empty(self) -> bool:
        return not self.files

    def load_all(self, max_files: Optional[int] = None) -> list[np.ndarray]:
        """Load the corpus into memory once; it is small and reused heavily."""
        if self._cache:
            return self._cache

        files = self.files
        if max_files:
            files = files[:max_files]

        for path in files:
            try:
                audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != self.sample_rate or len(audio) < self.sample_rate * 0.3:
                    continue
                self._cache.append(audio)
            except Exception:
                continue

        logger.info("Loaded %d noise files into memory", len(self._cache))
        return self._cache

    def random_segment(self, n_samples: int, rng: np.random.Generator) -> Optional[np.ndarray]:
        """A random slice of noise, tiled if the source is shorter than needed."""
        pool = self.load_all()
        if not pool:
            return None

        source = pool[rng.integers(len(pool))]
        if len(source) <= n_samples:
            reps = int(np.ceil(n_samples / max(len(source), 1)))
            source = np.tile(source, reps)
        start = int(rng.integers(0, max(1, len(source) - n_samples)))
        return source[start:start + n_samples].astype(np.float32)

    def mix(self, speech: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
        """Mix noise under speech at a target SNR."""
        noise = self.random_segment(len(speech), rng)
        if noise is None:
            return speech

        speech_power = float(np.mean(speech ** 2))
        noise_power = float(np.mean(noise ** 2))
        if speech_power <= 1e-10 or noise_power <= 1e-10:
            return speech

        scale = np.sqrt(speech_power / (noise_power * (10 ** (snr_db / 10.0))))
        mixed = speech + noise * scale
        peak = float(np.abs(mixed).max())
        if peak > 1.0:
            mixed = mixed / peak
        return mixed.astype(np.float32)

    def stats(self) -> dict:
        files = self.files
        total = 0.0
        for path in files:
            try:
                info = sf.info(str(path))
                total += info.duration
            except Exception:
                continue
        return {
            "files": len(files),
            "from_clips": len(list(self.from_clips_dir.glob("*.wav"))),
            "imported": len(list(self.imported_dir.glob("*.wav"))),
            "total_duration_s": round(total, 1),
        }
