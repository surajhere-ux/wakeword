"""Shared audio front-end.

Training and inference must see byte-identical features or the model silently
degrades. Everything that turns audio into model input lives here, and both
the offline dataset builder and the streaming detector drive it through
:class:`Frontend`.

Two front-end versions exist:

``v1`` -- log-mel dB, ``center=True``, no normalization. This is what the
currently deployed ONNX model was trained on; it is kept so an existing model
keeps working after an upgrade.

``v2`` -- magnitude mel + PCEN, ``center=False``. PCEN divides out a running
estimate of the background level, which is what lets the detector survive
music and room noise. ``center=False`` makes every frame a pure function of an
absolute audio position, which is what makes exact incremental streaming
possible.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import yaml
from scipy import fft as scipy_fft

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_CONFIG_CACHE: dict[str, dict] = {}


def load_config(config_path: str = "config.yaml", use_cache: bool = False) -> dict:
    """Load the central YAML configuration."""
    if use_cache and config_path in _CONFIG_CACHE:
        return copy.deepcopy(_CONFIG_CACHE[config_path])
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    _CONFIG_CACHE[config_path] = config
    return copy.deepcopy(config)


def save_config(config: dict, config_path: str = "config.yaml") -> None:
    """Write the config back, preserving key order."""
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)
    _CONFIG_CACHE.pop(config_path, None)


# ---------------------------------------------------------------------------
# Front-end specification
# ---------------------------------------------------------------------------

#: The legacy front-end. Do not change these numbers -- models/wake_word.onnx
#: was trained against them.
FRONTEND_V1: dict = {
    "version": 1,
    "sample_rate": 16000,
    "n_mels": 80,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "fmin": 60.0,
    "fmax": 7800.0,
    "n_frames": 151,
    "center": True,
    "power": 2.0,
    "normalization": "none",
    "top_db": 80.0,
}

FRONTEND_V2: dict = {
    "version": 2,
    "sample_rate": 16000,
    "n_mels": 80,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "fmin": 60.0,
    "fmax": 7800.0,
    "n_frames": 151,
    "center": False,
    "power": 1.0,
    "normalization": "pcen",
    "pcen": {
        "time_constant": 0.400,
        "alpha": 0.98,
        "delta": 2.0,
        "r": 0.5,
        "eps": 1e-6,
    },
}


def frontend_from_config(config: dict) -> dict:
    """Build a front-end spec from ``config.yaml``."""
    feat = config["features"]
    normalization = feat.get("normalization", "pcen")

    base = copy.deepcopy(FRONTEND_V1 if normalization == "none" else FRONTEND_V2)
    base.update(
        sample_rate=config["audio"]["sample_rate"],
        n_mels=feat["n_mels"],
        n_fft=feat["n_fft"],
        hop_length=feat["hop_length"],
        win_length=feat["win_length"],
        fmin=float(feat["fmin"]),
        fmax=float(feat["fmax"]),
        normalization=normalization,
    )
    if normalization == "pcen" and "pcen" in feat:
        base["pcen"] = dict(feat["pcen"])

    # The window length is derived from the frame count so that offline and
    # streaming agree exactly.
    duration = config.get("data_generation", {}).get("target_duration_s", 1.5)
    if base["center"]:
        base["n_frames"] = int(duration * base["sample_rate"]) // base["hop_length"] + 1
    else:
        base["n_frames"] = FRONTEND_V1["n_frames"]
    return base


def spec_n_samples(spec: dict) -> int:
    """Number of audio samples the spec's frame count requires."""
    if spec["center"]:
        return (spec["n_frames"] - 1) * spec["hop_length"]
    return spec["n_fft"] + (spec["n_frames"] - 1) * spec["hop_length"]


def save_frontend_spec(spec: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(spec, indent=2), encoding="utf-8")


def load_frontend_spec(path: str | Path) -> Optional[dict]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


# ---------------------------------------------------------------------------
# Front-end
# ---------------------------------------------------------------------------


class Frontend:
    """Turns audio into model input. Stateless; safe to share between threads."""

    def __init__(self, spec: Optional[dict] = None):
        self.spec = copy.deepcopy(spec or FRONTEND_V2)

        self.sr: int = self.spec["sample_rate"]
        self.n_mels: int = self.spec["n_mels"]
        self.n_fft: int = self.spec["n_fft"]
        self.hop_length: int = self.spec["hop_length"]
        self.win_length: int = self.spec["win_length"]
        self.n_frames: int = self.spec["n_frames"]
        self.center: bool = self.spec["center"]
        self.power: float = self.spec["power"]
        self.normalization: str = self.spec["normalization"]
        self.n_samples: int = spec_n_samples(self.spec)

        self._mel_fb = librosa.filters.mel(
            sr=self.sr,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            fmin=self.spec["fmin"],
            fmax=self.spec["fmax"],
        ).astype(np.float32)

        self._window = librosa.filters.get_window("hann", self.win_length, fftbins=True)
        self._window = librosa.util.pad_center(self._window, size=self.n_fft).astype(np.float32)

    # -- mel ---------------------------------------------------------------

    def mel(self, audio: np.ndarray) -> np.ndarray:
        """Mel spectrogram, shape ``(n_mels, time)``, linear scale."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)

        if self.center:
            # v1 parity: defer to librosa exactly as the original code did.
            return librosa.feature.melspectrogram(
                y=audio,
                sr=self.sr,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                fmin=self.spec["fmin"],
                fmax=self.spec["fmax"],
                power=self.power,
            ).astype(np.float32)

        return self._mel_uncentered(audio)

    def _mel_uncentered(self, audio: np.ndarray) -> np.ndarray:
        """``center=False`` mel. Frame *t* covers ``[t*hop, t*hop + n_fft)``.

        This makes each frame a pure function of an absolute audio position,
        which is what lets the streaming extractor compute only the new frames.
        """
        if len(audio) < self.n_fft:
            audio = np.pad(audio, (0, self.n_fft - len(audio)))

        n = 1 + (len(audio) - self.n_fft) // self.hop_length
        frames = np.lib.stride_tricks.as_strided(
            audio,
            shape=(self.n_fft, n),
            strides=(audio.strides[0], self.hop_length * audio.strides[0]),
        )
        # scipy's pocketfft keeps float32 in float32 and is several times
        # faster than numpy's here; both the offline and streaming paths use
        # this same call, so they stay bit-identical.
        windowed = np.ascontiguousarray(frames * self._window[:, None])
        spec = scipy_fft.rfft(windowed, axis=0)
        mag = np.abs(spec)
        if self.power != 1.0:
            mag = mag ** self.power
        return (self._mel_fb @ mag).astype(np.float32)

    # -- normalization -----------------------------------------------------

    def normalize(self, mel: np.ndarray) -> np.ndarray:
        """Apply the spec's normalization to a ``(n_mels, time)`` mel."""
        if self.normalization == "pcen":
            p = self.spec["pcen"]
            return librosa.pcen(
                mel,
                sr=self.sr,
                hop_length=self.hop_length,
                gain=p["alpha"],
                bias=p["delta"],
                power=p["r"],
                time_constant=p["time_constant"],
                eps=p["eps"],
            ).astype(np.float32)

        if self.normalization == "cmvn":
            db = librosa.power_to_db(mel, ref=1.0, top_db=self.spec.get("top_db", 80.0))
            mean = db.mean(axis=1, keepdims=True)
            std = db.std(axis=1, keepdims=True) + 1e-5
            return ((db - mean) / std).astype(np.float32)

        # "none" -- legacy log-mel dB
        return librosa.power_to_db(
            mel, ref=1.0, top_db=self.spec.get("top_db", 80.0)
        ).astype(np.float32)

    # -- public API --------------------------------------------------------

    def features(self, audio: np.ndarray) -> np.ndarray:
        """Full pipeline. Returns ``(n_frames, n_mels)`` float32."""
        audio = pad_or_trim(np.asarray(audio, dtype=np.float32).reshape(-1), self.n_samples)
        out = self.normalize(self.mel(audio)).T
        return self._fit_frames(out)

    def model_input(self, audio: np.ndarray) -> np.ndarray:
        """Features with the trailing channel axis: ``(n_frames, n_mels, 1)``."""
        return self.features(audio)[..., np.newaxis]

    def _fit_frames(self, feats: np.ndarray) -> np.ndarray:
        """Pad or trim the time axis to exactly ``n_frames``."""
        t = feats.shape[0]
        if t == self.n_frames:
            return np.ascontiguousarray(feats, dtype=np.float32)
        if t < self.n_frames:
            pad = self.n_frames - t
            fill = float(feats.min()) if t else 0.0
            feats = np.pad(feats, ((0, pad), (0, 0)), constant_values=fill)
        else:
            feats = feats[: self.n_frames]
        return np.ascontiguousarray(feats, dtype=np.float32)


# ---------------------------------------------------------------------------
# Small helpers (kept for backwards compatibility)
# ---------------------------------------------------------------------------


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Peak-normalize audio to [-1.0, 1.0]."""
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return (audio / peak).astype(np.float32) if peak > 0 else audio


def load_audio(path: str, sr: int = 16000, duration: float | None = None) -> np.ndarray:
    """Load an audio file, resample to ``sr``, return float32 mono."""
    audio, _ = librosa.load(path, sr=sr, mono=True, duration=duration)
    return audio.astype(np.float32)


def pad_or_trim(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Pad with zeros or trim audio to exactly ``target_length`` samples."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) >= target_length:
        return audio[:target_length]
    return np.pad(audio, (0, target_length - len(audio)), mode="constant")


def pcm_to_float(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw 16-bit PCM bytes to float32 in [-1, 1]."""
    return np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0


def rms_dbfs(audio: np.ndarray) -> float:
    """RMS level in dBFS; -120.0 for digital silence."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio))))
    return -120.0 if rms <= 1e-10 else float(20.0 * np.log10(rms))


# -- legacy shims used by older call sites ----------------------------------


def audio_to_mel_spectrogram(audio: np.ndarray, sr: int = 16000, n_mels: int = 80,
                             n_fft: int = 512, hop_length: int = 160,
                             win_length: int = 400, fmin: float = 60.0,
                             fmax: float = 7800.0) -> np.ndarray:
    """v1 log-mel dB, shape ``(time, n_mels)``. Kept for the legacy model path."""
    spec = dict(FRONTEND_V1, sample_rate=sr, n_mels=n_mels, n_fft=n_fft,
                hop_length=hop_length, win_length=win_length, fmin=fmin, fmax=fmax)
    fe = Frontend(spec)
    return fe.normalize(fe.mel(audio)).T


def compute_mel_from_config(audio: np.ndarray, config: dict) -> np.ndarray:
    """Compute features for ``audio`` using the config's front-end."""
    return Frontend(frontend_from_config(config)).features(audio)
