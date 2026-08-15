"""
Audio stream manager — handles microphone input with device selection,
error recovery, and optional clip saving around detection events.
"""

import queue
import threading
import numpy as np
import sounddevice as sd
from typing import Callable, Optional

from utils.logger import get_logger

logger = get_logger("engine.audio")


class AudioStream:
    """
    Real-time microphone audio capture using sounddevice.
    Provides audio frames via a thread-safe queue.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_samples: int = 1280,
        device: Optional[int] = None,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_samples = chunk_samples
        self.device = device
        
        self._queue: queue.Queue = queue.Queue(maxsize=100)
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self._overflow_count = 0

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback invoked by sounddevice on each audio chunk."""
        if status:
            if status.input_overflow:
                self._overflow_count += 1
                if self._overflow_count % 50 == 1:
                    logger.warning(f"Audio input overflow (count: {self._overflow_count})")
        
        # indata is float32 in [-1, 1] from sounddevice
        audio_chunk = indata[:, 0].copy() if self.channels == 1 else indata.copy()
        
        try:
            self._queue.put_nowait(audio_chunk)
        except queue.Full:
            # Drop oldest frame to prevent lag
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(audio_chunk)

    def start(self):
        """Start capturing audio from the microphone."""
        if self._running:
            logger.warning("Audio stream already running")
            return
        
        logger.info(f"Opening audio stream: sr={self.sample_rate}, chunk={self.chunk_samples}, device={self.device}")
        
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.chunk_samples,
            device=self.device,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._running = True
        logger.info("Audio stream started")

    def stop(self):
        """Stop the audio stream."""
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Audio stream stopped")

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Read the next audio chunk (blocking with timeout)."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> list:
        """Read all available chunks without blocking."""
        chunks = []
        while True:
            try:
                chunks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return chunks

    @property
    def is_running(self) -> bool:
        return self._running

    @staticmethod
    def list_devices() -> list:
        """List all available audio input devices."""
        devices = sd.query_devices()
        inputs = []
        for i, d in enumerate(devices):
            if d["max_input_channels"] > 0:
                inputs.append({
                    "index": i,
                    "name": d["name"],
                    "channels": d["max_input_channels"],
                    "sample_rate": d["default_samplerate"],
                })
        return inputs
