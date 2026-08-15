"""
Audio data augmentation pipeline.
Applies realistic transformations to training samples for robustness.
"""

import random
import numpy as np
from pathlib import Path

from utils.logger import get_logger
from utils.audio_utils import load_config

logger = get_logger("data_gen.augment")

try:
    import audiomentations as am
    HAS_AUDIOMENTATIONS = True
except ImportError:
    HAS_AUDIOMENTATIONS = False
    logger.warning("audiomentations not installed — falling back to manual augmentation")


class AudioAugmentor:
    """Applies diverse audio augmentations to training samples."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.sr = self.config["audio"]["sample_rate"]
        gen_cfg = self.config["data_generation"]
        self.augmentations_per_sample = gen_cfg["augmentations_per_sample"]
        
        if HAS_AUDIOMENTATIONS:
            self.augment_pipeline = am.Compose([
                am.AddGaussianNoise(min_amplitude=0.002, max_amplitude=0.02, p=0.6),
                am.AddGaussianSNR(min_snr_db=gen_cfg["noise_snr_range"][0],
                                   max_snr_db=gen_cfg["noise_snr_range"][1], p=0.5),
                am.TimeStretch(min_rate=gen_cfg["speed_range"][0],
                               max_rate=gen_cfg["speed_range"][1], p=0.4),
                am.PitchShift(min_semitones=gen_cfg["pitch_shift_range"][0],
                              max_semitones=gen_cfg["pitch_shift_range"][1], p=0.4),
                am.RoomSimulator(p=0.3),
                am.Gain(min_gain_db=gen_cfg["gain_range"][0],
                        max_gain_db=gen_cfg["gain_range"][1], p=0.5),
                am.PolarityInversion(p=0.1),
                am.BandPassFilter(min_center_freq=200, max_center_freq=4000, p=0.2),
                am.ClippingDistortion(max_percentile_threshold=10, p=0.1),
            ])
        else:
            self.augment_pipeline = None

    def augment_sample(self, audio: np.ndarray) -> np.ndarray:
        """Apply a random augmentation to a single sample."""
        audio = audio.astype(np.float32)
        
        if self.augment_pipeline is not None:
            return self.augment_pipeline(samples=audio, sample_rate=self.sr)
        else:
            return self._manual_augment(audio)

    def _manual_augment(self, audio: np.ndarray) -> np.ndarray:
        """Fallback augmentation without audiomentations library."""
        augmented = audio.copy()
        
        # Random gain
        if random.random() < 0.5:
            gain_db = random.uniform(-6, 6)
            augmented *= 10 ** (gain_db / 20)
        
        # Add Gaussian noise
        if random.random() < 0.6:
            noise_level = random.uniform(0.002, 0.02)
            noise = np.random.randn(len(augmented)).astype(np.float32) * noise_level
            augmented += noise
        
        # Time shift
        if random.random() < 0.4:
            shift = random.randint(-int(self.sr * 0.1), int(self.sr * 0.1))
            augmented = np.roll(augmented, shift)
            if shift > 0:
                augmented[:shift] = 0
            elif shift < 0:
                augmented[shift:] = 0
        
        # Polarity inversion
        if random.random() < 0.1:
            augmented = -augmented
        
        # Clip to valid range
        augmented = np.clip(augmented, -1.0, 1.0)
        
        return augmented

    def generate_augmented_batch(self, audio: np.ndarray, n: int = None) -> list:
        """Generate multiple augmented versions of a single sample."""
        if n is None:
            n = self.augmentations_per_sample
        
        augmented = []
        for _ in range(n):
            aug = self.augment_sample(audio)
            augmented.append(aug)
        
        return augmented
