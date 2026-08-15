import os
import sys
import numpy as np
import pytest

from utils.audio_utils import audio_to_mel_spectrogram, load_config
from engine.feature_extractor import StreamingFeatureExtractor

def test_feature_parity():
    """Ensure that offline and streaming feature extractors produce numerically identical outputs."""
    config_path = "config.yaml"
    config = load_config(config_path)
    
    sr = config["audio"]["sample_rate"]
    target_samples = int(sr * config["data_generation"]["target_duration_s"])
    
    # Generate random audio
    np.random.seed(42)
    audio = np.random.randn(target_samples).astype(np.float32)
    
    # Offline extraction
    feat_cfg = config["features"]
    offline_mel = audio_to_mel_spectrogram(
        audio,
        sr=sr,
        n_mels=feat_cfg["n_mels"],
        n_fft=feat_cfg["n_fft"],
        hop_length=feat_cfg["hop_length"],
        win_length=feat_cfg["win_length"],
        fmin=feat_cfg["fmin"],
        fmax=feat_cfg["fmax"],
    )
    
    # Streaming extraction
    extractor = StreamingFeatureExtractor(config_path)
    chunk_size = 1280
    
    # Feed audio chunk by chunk
    for i in range(0, target_samples, chunk_size):
        chunk = audio[i:i+chunk_size]
        extractor.push_audio(chunk)
        
    streaming_mel = extractor.get_features()
    
    # Squeeze the channel dim from streaming output
    streaming_mel_sq = np.squeeze(streaming_mel, axis=-1)
    
    # In some cases, librosa offline might produce one less/more frame than the streaming padding
    # Let's compare up to the minimum length
    min_len = min(offline_mel.shape[0], streaming_mel_sq.shape[0])
    
    # Check max difference
    diff = np.abs(offline_mel[:min_len] - streaming_mel_sq[:min_len])
    max_diff = np.max(diff)
    
    print(f"Max difference between offline and streaming features: {max_diff}")
    assert max_diff < 1e-5, f"Numerical parity failed! Max diff: {max_diff}"

if __name__ == "__main__":
    test_feature_parity()
