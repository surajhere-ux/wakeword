"""Rolling audio capture for active learning.

Keeps the last few seconds of microphone audio so that when something
interesting happens -- a trigger, a near miss, a random background sample --
the clip can be written *including the audio that led up to it*.

Changes from the first version:

* The worker blocks on the queue instead of polling ten times a second.
* One SQLite connection is reused (via :class:`ClipRepository`) instead of
  opening a new one per clip.
* Captures are rate limited. Near misses were firing every 2-5 seconds while
  music played, which filled the disk and burned CPU on WAV writes.
* Clips are content-hashed on write, so duplicates never enter the dataset.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from data_store import ClipRepository
from utils.logger import get_logger

logger = get_logger("engine.capture")

_SENTINEL = object()


class RollingCapture:
    """Pre/post-roll audio buffer that persists clips through the repository."""

    def __init__(
        self,
        repo: ClipRepository,
        sample_rate: int = 16000,
        pre_seconds: float = 2.0,
        post_seconds: float = 1.5,
        base_dir: str = "data/live",
        max_clips_per_minute: int = 6,
    ):
        self.repo = repo
        self.sample_rate = sample_rate
        self.pre_samples = int(pre_seconds * sample_rate)
        self.post_samples = int(post_seconds * sample_rate)
        self.max_clips_per_minute = max_clips_per_minute

        self.raw_dir = Path(base_dir) / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        # Extra headroom so post-roll is always available when a job matures.
        self.buffer_size = self.pre_samples + self.post_samples + sample_rate
        self._buffer = np.zeros(self.buffer_size, dtype=np.float32)
        self._lock = threading.Lock()

        self._queue: queue.Queue = queue.Queue(maxsize=64)
        self._recent: deque[float] = deque(maxlen=max(1, max_clips_per_minute))
        self._running = True
        self._saved = 0
        self._dropped = 0

        self._worker = threading.Thread(
            target=self._capture_worker, name="rolling-capture", daemon=True
        )
        self._worker.start()

    # -- audio in ----------------------------------------------------------

    def push_audio(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = len(chunk)
        if n == 0:
            return
        with self._lock:
            if n >= self.buffer_size:
                self._buffer[:] = chunk[-self.buffer_size:]
            else:
                self._buffer[:-n] = self._buffer[n:]
                self._buffer[-n:] = chunk

    def _recent_audio(self, n_samples: int) -> np.ndarray:
        n_samples = min(n_samples, self.buffer_size)
        with self._lock:
            return self._buffer[-n_samples:].copy()

    # -- triggering --------------------------------------------------------

    def rate_limited(self) -> bool:
        """True if we have already saved our quota for the last minute."""
        if self.max_clips_per_minute <= 0:
            return True
        now = time.time()
        while self._recent and now - self._recent[0] > 60.0:
            self._recent.popleft()
        return len(self._recent) >= self.max_clips_per_minute

    def trigger_capture(self, metadata: dict) -> Optional[str]:
        """Snapshot the pre-roll now; the worker adds the post-roll later."""
        if not self._running:
            return None

        if self.rate_limited():
            self._dropped += 1
            if self._dropped % 20 == 1:
                logger.info(
                    "Capture rate limit reached (%d/min); %d clips skipped so far",
                    self.max_clips_per_minute, self._dropped,
                )
            return None

        clip_id = str(uuid.uuid4())
        job = {
            "clip_id": clip_id,
            "pre_audio": self._recent_audio(self.pre_samples),
            "metadata": metadata,
            "ready_at": time.time() + self.post_samples / self.sample_rate,
        }

        try:
            self._queue.put_nowait(job)
        except queue.Full:
            self._dropped += 1
            return None

        self._recent.append(time.time())
        return clip_id

    # -- worker ------------------------------------------------------------

    def _capture_worker(self) -> None:
        """Blocks on the queue, then waits out each job's post-roll."""
        pending: list[dict] = []

        while self._running or pending:
            # Sleep exactly as long as the soonest pending job needs.
            if pending:
                timeout = max(0.0, min(j["ready_at"] for j in pending) - time.time())
            else:
                timeout = 1.0

            try:
                job = self._queue.get(timeout=timeout)
                if job is _SENTINEL:
                    break
                pending.append(job)
            except queue.Empty:
                pass

            now = time.time()
            due = [j for j in pending if now >= j["ready_at"]]
            pending = [j for j in pending if now < j["ready_at"]]

            for job in due:
                try:
                    self._finish_capture(job)
                except Exception as exc:
                    logger.error("Failed to save clip %s: %s", job["clip_id"], exc)

    def _finish_capture(self, job: dict) -> None:
        post_audio = self._recent_audio(self.post_samples)
        audio = np.concatenate([job["pre_audio"], post_audio])

        clip_id = job["clip_id"]
        meta = job["metadata"]
        audio_path = self.raw_dir / f"{clip_id}.wav"

        sf.write(str(audio_path), audio, self.sample_rate, subtype="PCM_16")

        stored = self.repo.add_clip(
            audio_path=audio_path,
            audio=audio,
            clip_id=clip_id,
            source=meta.get("source", "live_microphone"),
            contributor=meta.get("contributor", "me"),
            candidate_type=meta.get("candidate_type", "triggered"),
            label=meta.get("label", "unreviewed"),
            tags=meta.get("tags"),
            prompt=meta.get("prompt"),
            session_id=meta.get("session_id", ""),
            speaker_id=meta.get("speaker_id", ""),
            device_id=meta.get("device_id", "default"),
            sample_rate=self.sample_rate,
            raw_peak_score=meta.get("raw_peak_score", 0.0),
            smoothed_peak_score=meta.get("smoothed_peak_score", 0.0),
            threshold=meta.get("threshold", 0.0),
            score_trace=meta.get("score_trace"),
            label_source=meta.get("label_source"),
            notes=meta.get("notes", ""),
        )

        if stored is None:
            # Byte-identical clip already on disk -- do not keep a second copy.
            audio_path.unlink(missing_ok=True)
            return

        self._saved += 1
        logger.debug("Saved clip %s (%s)", clip_id, meta.get("candidate_type"))

    # -- lifecycle ---------------------------------------------------------

    @property
    def stats(self) -> dict:
        return {"saved": self._saved, "skipped": self._dropped, "queued": self._queue.qsize()}

    def stop(self) -> None:
        self._running = False
        try:
            self._queue.put_nowait(_SENTINEL)
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)
