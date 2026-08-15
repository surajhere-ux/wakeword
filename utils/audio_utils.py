"""
Shared audio utilities — feature extraction, normalization, I/O.
Used by both training and inference to guarantee identical preprocessing.
"""

import numpy as np
import librosa
import yaml
from pathlib import Path


def load_config(config_path: str = "config.yaml") -> dict:
    """Load the central YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def audio_to_mel_spectrogram(
    audio: np.ndarray,
    sr: int = 16000,
    n_mels: int = 80,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int = 400,
    fmin: float = 60.0,
    fmax: float = 7800.0,
) -> np.ndarray:
    """
    Convert a 1-D float32 audio array to a log-Mel spectrogram.
    
    Returns:
        np.ndarray of shape (time_steps, n_mels), float32, in dB scale.
    """
    # Ensure float32
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    
    # Compute mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    
    # Convert to log scale (dB) with fixed reference to preserve volume differences
    mel_db = librosa.power_to_db(mel, ref=1.0, top_db=80.0)
    
    # Transpose to (time_steps, n_mels) — "channels last" convention
    return mel_db.T.astype(np.float32)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Peak-normalize audio to [-1.0, 1.0]."""
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak
    return audio.astype(np.float32)


def load_audio(path: str, sr: int = 16000, duration: float = None) -> np.ndarray:
    """Load an audio file, resample to target sr, return float32 mono."""
    audio, _ = librosa.load(path, sr=sr, mono=True, duration=duration)
    return audio.astype(np.float32)


def pad_or_trim(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Pad with zeros or trim audio to exactly target_length samples."""
    if len(audio) >= target_length:
        return audio[:target_length]
    else:
        return np.pad(audio, (0, target_length - len(audio)), mode="constant")


def pcm_to_float(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw 16-bit PCM bytes to float32 in [-1, 1]."""
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    return audio / 32768.0


def compute_mel_from_config(audio: np.ndarray, config: dict) -> np.ndarray:
    """Compute mel spectrogram using settings from config dict."""
    feat = config["features"]
    return audio_to_mel_spectrogram(
        audio,
        sr=config["audio"]["sample_rate"],
        n_mels=feat["n_mels"],
        n_fft=feat["n_fft"],
        hop_length=feat["hop_length"],
        win_length=feat["win_length"],
        fmin=feat["fmin"],
        fmax=feat["fmax"],
    )
