"""Thread-safe streaming log-Mel feature extraction."""

import threading

import librosa
import numpy as np

from utils.audio_utils import load_config


class StreamingFeatureExtractor:
    """Maintain a chronological audio window matching training preprocessing."""

    def __init__(self, config_path: str = "config.yaml"):
        config = load_config(config_path)
        self.sr = config["audio"]["sample_rate"]
        self.n_mels = config["features"]["n_mels"]
        self.n_fft = config["features"]["n_fft"]
        self.hop_length = config["features"]["hop_length"]
        self.win_length = config["features"]["win_length"]
        self.fmin = config["features"]["fmin"]
        self.fmax = config["features"]["fmax"]

        self.target_duration = config["data_generation"]["target_duration_s"]
        self.target_samples = int(self.sr * self.target_duration)
        self.target_time_steps = (self.target_samples // self.hop_length) + 1

        self._buffer = np.zeros(self.target_samples, dtype=np.float32)
        self._buffer_pos = 0
        self._frames_received = 0
        self._samples_received = 0
        self._lock = threading.RLock()

    def push_audio(self, chunk: np.ndarray):
        """Push mono float audio into the circular buffer."""
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = len(chunk)
        if n == 0:
            return

        with self._lock:
            if n >= self.target_samples:
                self._buffer[:] = chunk[-self.target_samples:]
                self._buffer_pos = 0
            else:
                space = self.target_samples - self._buffer_pos
                if n <= space:
                    self._buffer[self._buffer_pos:self._buffer_pos + n] = chunk
                    self._buffer_pos += n
                    if self._buffer_pos == self.target_samples:
                        self._buffer_pos = 0
                else:
                    self._buffer[self._buffer_pos:] = chunk[:space]
                    remaining = n - space
                    self._buffer[:remaining] = chunk[space:]
                    self._buffer_pos = remaining

            self._frames_received += 1
            self._samples_received += n

    def get_audio_snapshot(self) -> np.ndarray:
        """Return the current window in chronological order."""
        with self._lock:
            if self._buffer_pos == 0:
                return self._buffer.copy()
            return np.concatenate((
                self._buffer[self._buffer_pos:],
                self._buffer[:self._buffer_pos],
            ))

    def _mel(self, audio: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sr,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            fmin=self.fmin,
            fmax=self.fmax,
            power=2.0,
        )
        return librosa.power_to_db(mel, ref=1.0, top_db=80.0).astype(np.float32)

    def get_features(self) -> np.ndarray:
        """Return shape ``(time, mels, 1)`` for model inference."""
        mel_db = self._mel(self.get_audio_snapshot()).T
        if mel_db.shape[0] < self.target_time_steps:
            pad = self.target_time_steps - mel_db.shape[0]
            mel_db = np.pad(
                mel_db,
                ((0, pad), (0, 0)),
                mode="constant",
                constant_values=mel_db.min(),
            )
        elif mel_db.shape[0] > self.target_time_steps:
            mel_db = mel_db[:self.target_time_steps]
        return mel_db[..., np.newaxis]

    def get_raw_mel(self) -> np.ndarray:
        """Return shape ``(mels, time)`` for visualization."""
        return self._mel(self.get_audio_snapshot())

    @property
    def is_buffer_full(self) -> bool:
        return self._samples_received >= self.target_samples

    def reset(self):
        with self._lock:
            self._buffer[:] = 0
            self._buffer_pos = 0
            self._frames_received = 0
            self._samples_received = 0
