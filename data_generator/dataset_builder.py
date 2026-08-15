"""
Dataset builder — orchestrates synthesis, augmentation, feature extraction,
and train/val/test splitting into ready-to-train numpy arrays.
"""

import asyncio
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sqlite3
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from utils.logger import get_logger
from utils.audio_utils import load_config, compute_mel_from_config, pad_or_trim
from data_generator.synthesizer import WakeWordSynthesizer
from data_generator.augmentor import AudioAugmentor

logger = get_logger("data_gen.builder")


class DatasetBuilder:
    """End-to-end dataset creation: synthesize → augment → features → split."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.sr = self.config["audio"]["sample_rate"]
        self.target_samples = int(self.sr * self.config["data_generation"]["target_duration_s"])
        
        self.data_dir = Path(self.config["paths"]["data_dir"])
        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        self.synthesizer = WakeWordSynthesizer(config_path)
        self.augmentor = AudioAugmentor(config_path)

    async def step1_synthesize(self) -> dict:
        """Generate raw audio samples via TTS."""
        logger.info("--- Step 1: Synthesizing audio samples ---")
        return await self.synthesizer.generate_all()

    def step2_augment_and_extract(self) -> dict:
        """Augment samples and extract mel spectrograms."""
        logger.info("--- Step 2: Augmenting & extracting features ---")
        
        positive_dir = self.data_dir / "positive"
        negative_dir = self.data_dir / "negative"
        
        all_features = []
        all_labels = []
        all_groups = []
        
        # Process positive samples
        pos_files = sorted(positive_dir.glob("*.npy"))
        logger.info(f"Processing {len(pos_files)} positive samples (+ augmentations)")
        
        for f in tqdm(pos_files, desc="Positive features"):
            audio = np.load(f)
            audio = pad_or_trim(audio, self.target_samples)
            
            # Original
            mel = compute_mel_from_config(audio, self.config)
            all_features.append(mel)
            all_labels.append(1)
            group_name = f.stem.split('_')[1] if len(f.stem.split('_')) > 1 else "unknown"
            all_groups.append(group_name)
            
            # Augmented variants
            aug_count = self.config["data_generation"]["augmentations_per_sample"]
            for aug_audio in self.augmentor.generate_augmented_batch(audio, n=aug_count):
                aug_audio = pad_or_trim(aug_audio, self.target_samples)
                mel_aug = compute_mel_from_config(aug_audio, self.config)
                all_features.append(mel_aug)
                all_labels.append(1)
                all_groups.append(group_name)
        
        # Process negative samples (with fewer augmentations)
        neg_files = sorted(negative_dir.glob("*.npy"))
        logger.info(f"Processing {len(neg_files)} negative samples (+ augmentations)")
        
        neg_aug_count = max(1, aug_count // 2)
        for f in tqdm(neg_files, desc="Negative features"):
            audio = np.load(f)
            audio = pad_or_trim(audio, self.target_samples)
            
            mel = compute_mel_from_config(audio, self.config)
            all_features.append(mel)
            all_labels.append(0)
            group_name = f.stem.split('_')[1] if len(f.stem.split('_')) > 1 else "unknown"
            all_groups.append(group_name)
            
            for aug_audio in self.augmentor.generate_augmented_batch(audio, n=neg_aug_count):
                aug_audio = pad_or_trim(aug_audio, self.target_samples)
                mel_aug = compute_mel_from_config(aug_audio, self.config)
                all_features.append(mel_aug)
                all_labels.append(0)
                all_groups.append(group_name)
        
        # Process Active Learning Data (from dashboard)
        db_path = self.data_dir / "live" / "metadata.db"
        if db_path.exists():
            logger.info("Processing Active Learning samples from live database...")
            conn = sqlite3.connect(db_path)
            c = conn.cursor()
            c.execute("SELECT audio_path, candidate_type, label FROM clips WHERE label IN ('correct', 'false_positive', 'missed')")
            rows = c.fetchall()
            conn.close()
            
            live_pos = 0
            live_neg = 0
            for row in tqdm(rows, desc="Active Learning features"):
                audio_path, c_type, label = row
                
                # Determine ground truth label based on user review
                if label == 'missed':
                    y = 1
                elif label == 'false_positive':
                    y = 0
                elif label == 'correct':
                    y = 1 if c_type == 'triggered' else 0
                else:
                    continue
                
                try:
                    import soundfile as sf
                    audio, _ = sf.read(audio_path)
                    audio = pad_or_trim(audio, self.target_samples)
                    
                    # Add original
                    mel = compute_mel_from_config(audio, self.config)
                    all_features.append(mel)
                    all_labels.append(y)
                    all_groups.append("live_user")
                    if y == 1: live_pos += 1
                    else: live_neg += 1
                    
                    # Heavily augment live data so it competes with synthetic volume
                    aug_count = 15 if y == 1 else 5  # Heavily augment missed (positive) samples
                    for aug_audio in self.augmentor.generate_augmented_batch(audio, n=aug_count):
                        aug_audio = pad_or_trim(aug_audio, self.target_samples)
                        mel_aug = compute_mel_from_config(aug_audio, self.config)
                        all_features.append(mel_aug)
                        all_labels.append(y)
                        all_groups.append("live_user")
                        if y == 1: live_pos += 1
                        else: live_neg += 1
                        
                except Exception as e:
                    logger.warning(f"Skipping {audio_path}: {e}")
                    
            logger.info(f"Added {live_pos} live positive and {live_neg} live negative samples.")
        
        features = np.array(all_features, dtype=np.float32)
        labels = np.array(all_labels, dtype=np.int32)
        groups = np.array(all_groups)
        
        logger.info(f"Total samples: {len(labels)} | Positive: {labels.sum()} | Negative: {(1-labels).sum()}")
        
        return {"features": features, "labels": labels, "groups": groups}

    def step3_split_and_save(self, features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
        """Split into train/val/test and save as .npy files using GroupShuffleSplit."""
        logger.info("--- Step 3: Splitting and saving dataset ---")
        
        val_split = self.config["training"]["validation_split"]
        test_split = self.config["training"]["test_split"]
        
        # First split: train+val vs test
        gss = GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=42)
        trainval_idx, test_idx = next(gss.split(features, labels, groups))
        
        X_trainval = features[trainval_idx]
        y_trainval = labels[trainval_idx]
        groups_trainval = groups[trainval_idx]
        X_test = features[test_idx]
        y_test = labels[test_idx]
        
        # Second split: train vs val
        val_fraction = val_split / (1 - test_split)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=42)
        train_idx, val_idx = next(gss2.split(X_trainval, y_trainval, groups_trainval))
        
        X_train = X_trainval[train_idx]
        y_train = y_trainval[train_idx]
        X_val = X_trainval[val_idx]
        y_val = y_trainval[val_idx]
        
        # Add channel dimension for Conv2D: (batch, time, mels, 1)
        X_train = X_train[..., np.newaxis]
        X_val = X_val[..., np.newaxis]
        X_test = X_test[..., np.newaxis]
        
        # Save
        np.save(self.processed_dir / "X_train.npy", X_train)
        np.save(self.processed_dir / "y_train.npy", y_train)
        np.save(self.processed_dir / "X_val.npy", X_val)
        np.save(self.processed_dir / "y_val.npy", y_val)
        np.save(self.processed_dir / "X_test.npy", X_test)
        np.save(self.processed_dir / "y_test.npy", y_test)
        
        stats = {
            "train": {"total": len(y_train), "positive": int(y_train.sum()), "shape": X_train.shape},
            "val": {"total": len(y_val), "positive": int(y_val.sum()), "shape": X_val.shape},
            "test": {"total": len(y_test), "positive": int(y_test.sum()), "shape": X_test.shape},
        }
        
        logger.info(f"Train: {stats['train']['total']} samples, shape {X_train.shape}")
        logger.info(f"Val:   {stats['val']['total']} samples, shape {X_val.shape}")
        logger.info(f"Test:  {stats['test']['total']} samples, shape {X_test.shape}")
        
        return stats

    async def build_full_dataset(self) -> dict:
        """Run the complete pipeline: synthesize → augment → split."""
        logger.info("Starting full dataset build pipeline")
        
        # Step 1: Synthesize
        synth_stats = await self.step1_synthesize()
        
        # Step 2: Augment & extract features
        data = self.step2_augment_and_extract()
        
        # Step 3: Split & save
        split_stats = self.step3_split_and_save(data["features"], data["labels"], data["groups"])
        
        logger.info(" Dataset build complete!")
        return {"synthesis": synth_stats, "splits": split_stats}
