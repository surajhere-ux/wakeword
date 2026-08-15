"""Offline vs streaming front-end parity.

If these diverge, the model is trained on one distribution and evaluated on
another, and accuracy quietly collapses. The incremental streaming extractor
must reproduce the offline pipeline exactly.
"""

import numpy as np
import pytest

from engine.feature_extractor import StreamingFeatureExtractor
from utils.audio_utils import (
    FRONTEND_V1,
    FRONTEND_V2,
    Frontend,
    frontend_from_config,
    load_config,
    spec_n_samples,
)

TOLERANCE = 1e-5


def _speechlike(n: int, seed: int = 0) -> np.ndarray:
    """Deterministic broadband signal with speech-ish amplitude modulation."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000.0
    carrier = sum(
        np.sin(2 * np.pi * f * t) / (i + 1)
        for i, f in enumerate((120.0, 340.0, 810.0, 1_900.0, 3_400.0))
    )
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t)
    noise = rng.normal(0, 0.05, n)
    return (0.3 * carrier * envelope + noise).astype(np.float32)


def _stream(extractor: StreamingFeatureExtractor, audio: np.ndarray, chunk: int):
    for i in range(0, len(audio), chunk):
        extractor.push_audio(audio[i : i + chunk])


@pytest.mark.parametrize("chunk_samples", [1280, 160, 512, 2000])
def test_incremental_mel_matches_offline(chunk_samples):
    """The rolling mel buffer must equal a full offline mel of the same window."""
    spec = FRONTEND_V2
    frontend = Frontend(spec)
    extractor = StreamingFeatureExtractor(spec=spec)

    # Stream well past one window so the buffer holds only real audio.
    audio = _speechlike(extractor.n_samples * 3, seed=1)
    _stream(extractor, audio, chunk_samples)

    window = extractor.get_audio_snapshot()
    expected = frontend.mel(window)
    actual = extractor.get_mel()

    assert actual.shape == expected.shape
    assert np.abs(actual - expected).max() < TOLERANCE, (
        f"incremental mel diverged by {np.abs(actual - expected).max():.2e} "
        f"at chunk={chunk_samples}"
    )


@pytest.mark.parametrize("chunk_samples", [1280, 320])
def test_streaming_features_match_offline(chunk_samples):
    """End-to-end: streamed model input equals offline model input."""
    spec = FRONTEND_V2
    frontend = Frontend(spec)
    extractor = StreamingFeatureExtractor(spec=spec)

    audio = _speechlike(extractor.n_samples * 3, seed=2)
    _stream(extractor, audio, chunk_samples)

    expected = frontend.model_input(extractor.get_audio_snapshot())
    actual = extractor.get_features()

    assert actual.shape == expected.shape == (spec["n_frames"], spec["n_mels"], 1)
    assert np.abs(actual - expected).max() < TOLERANCE


def test_legacy_v1_frontend_still_matches():
    """The v1 path must keep working so an existing ONNX model stays valid."""
    spec = FRONTEND_V1
    frontend = Frontend(spec)
    extractor = StreamingFeatureExtractor(spec=spec)

    audio = _speechlike(extractor.n_samples * 2, seed=3)
    _stream(extractor, audio, 1280)

    expected = frontend.model_input(extractor.get_audio_snapshot())
    actual = extractor.get_features()

    assert actual.shape == expected.shape
    assert np.abs(actual - expected).max() < TOLERANCE


def test_window_length_derives_from_frame_count():
    """Frames, not seconds, define the window -- otherwise streaming drifts."""
    assert spec_n_samples(FRONTEND_V2) == 512 + 150 * 160
    assert spec_n_samples(FRONTEND_V1) == 150 * 160


def test_pcen_is_deterministic_and_bounded():
    """PCEN must be reproducible and must actually compress dynamic range."""
    frontend = Frontend(FRONTEND_V2)
    quiet = _speechlike(frontend.n_samples, seed=4) * 0.02
    loud = quiet * 40.0

    a = frontend.features(quiet)
    b = frontend.features(quiet)
    assert np.array_equal(a, b), "PCEN is not deterministic"

    loud_feats = frontend.features(loud)
    # A 32 dB level change must not move PCEN output anywhere near that much.
    assert np.abs(loud_feats - a).max() < 5.0


def test_config_frontend_is_consistent():
    """The spec built from config.yaml must be internally coherent."""
    spec = frontend_from_config(load_config("config.yaml"))
    extractor = StreamingFeatureExtractor(spec=spec)
    frontend = Frontend(spec)

    audio = _speechlike(extractor.n_samples * 2, seed=5)
    _stream(extractor, audio, 1280)

    expected = frontend.model_input(extractor.get_audio_snapshot())
    assert np.abs(extractor.get_features() - expected).max() < TOLERANCE
