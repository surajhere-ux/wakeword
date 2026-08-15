"""Dataset assembly: sources -> augmentation -> features -> train/val/test.

Two structural changes from the first version:

**Memory.** Features used to accumulate in a Python list and then become one
``np.array`` -- 2.7 GB for the last build, and it grows with every clip you
record. Splits are now decided up front and written straight into
memory-mapped arrays, so peak RAM stays flat no matter how much data exists.

**Labels.** Clips come from :class:`ClipRepository` with unambiguous content
labels, instead of re-deriving intent from detector-outcome labels at build
time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from data_generator.augmentor import AudioAugmentor
from data_generator.noise_corpus import NoiseCorpus
from data_store import ClipRepository
from utils.audio_utils import Frontend, frontend_from_config, load_config, pad_or_trim
from utils.logger import get_logger

logger = get_logger("data_gen.builder")


@dataclass
class Source:
    """One piece of source audio and how many variants to make from it."""

    path: Optional[Path]
    label: int
    group: str
    augmentations: int
    kind: str = "npy"           # npy | wav | synthetic
    audio: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def count(self) -> int:
        return 1 + self.augmentations


class DatasetBuilder:
    """Turns every available source of audio into model-ready arrays."""

    def __init__(self, config_path: str = "config.yaml", repo: Optional[ClipRepository] = None):
        self.config_path = config_path
        self.config = load_config(config_path)

        self.sr = self.config["audio"]["sample_rate"]
        self.frontend = Frontend(frontend_from_config(self.config))
        self.n_samples = self.frontend.n_samples
        self.n_frames = self.frontend.n_frames
        self.n_mels = self.frontend.n_mels

        self.data_dir = Path(self.config["paths"]["data_dir"])
        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.repo = repo
        gen_cfg = self.config["data_generation"]
        bg_cfg = gen_cfg.get("background_noise", {})
        self.noise = NoiseCorpus(bg_cfg.get("noise_dir", "data/noise"), self.sr)
        self.augmentor = AudioAugmentor(config=self.config, noise=self.noise, seed=1234)

        self.aug_per_sample = int(gen_cfg["augmentations_per_sample"])
        self.noise_only_count = int(bg_cfg.get("noise_only_negatives", 0))

    # ------------------------------------------------------------------
    # Source collection
    # ------------------------------------------------------------------

    def collect_sources(self, ctx=None) -> list[Source]:
        """Every synthetic sample plus every labelled real recording."""
        sources: list[Source] = []

        for folder, label in (("positive", 1), ("negative", 0)):
            directory = self.data_dir / folder
            if not directory.exists():
                continue
            files = sorted(directory.glob("*.npy"))
            augs = self.aug_per_sample if label == 1 else max(1, self.aug_per_sample // 2)
            for path in files:
                parts = path.stem.split("_")
                group = f"tts_{parts[1]}" if len(parts) > 1 else "tts_unknown"
                sources.append(Source(path, label, group, augs, kind="npy"))
            if ctx:
                ctx.log(f"{len(files)} synthetic {folder} samples")

        if self.repo is not None:
            sources.extend(self._collect_repository_sources(ctx))

        noise_only = self.augmentor.noise_only_samples(self.noise_only_count, self.n_samples)
        for i, audio in enumerate(noise_only):
            sources.append(
                Source(None, 0, "noise_only", 0, kind="synthetic", audio=audio)
            )
        if noise_only and ctx:
            ctx.log(f"{len(noise_only)} noise-only negatives (music is never the wake word)")

        return sources

    def _collect_repository_sources(self, ctx=None) -> list[Source]:
        """Real recordings, grouped by contributor so no speaker spans splits."""
        clips = self.repo.training_clips(wake_word=self.config["wake_word"]["phrase"])
        sources: list[Source] = []
        counts = {"wake_word": 0, "hard_negative": 0, "background": 0}

        for clip in clips:
            path = self.repo.resolve_path(clip["audio_path"])
            if not path.exists():
                continue

            label = clip["target"]
            counts[clip["label"]] = counts.get(clip["label"], 0) + 1

            # Real recordings are scarce next to tens of thousands of synthetic
            # samples, so they are augmented harder to keep their influence.
            if clip["label"] == "wake_word":
                augs = self.aug_per_sample + 5
            elif clip["label"] == "background":
                augs = max(1, self.aug_per_sample // 3)
            else:
                augs = max(2, self.aug_per_sample // 2)

            group = f"live_{clip.get('contributor') or 'me'}"
            sources.append(Source(path, label, group, augs, kind="wav"))

        if ctx:
            ctx.log(
                f"Recorded clips — wake_word: {counts['wake_word']}, "
                f"hard_negative: {counts['hard_negative']}, "
                f"background: {counts['background']}"
            )
        return sources

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    def assign_splits(self, sources: list[Source], seed: int = 42) -> dict[str, list[Source]]:
        """Split by *group*, so the same voice never appears in two splits.

        Splitting per sample would leak: augmented variants of one recording
        would land on both sides and the test score would be fiction.
        """
        val_frac = float(self.config["training"]["validation_split"])
        test_frac = float(self.config["training"]["test_split"])

        groups: dict[str, list[Source]] = {}
        for source in sources:
            groups.setdefault(source.group, []).append(source)

        rng = np.random.default_rng(seed)
        names = sorted(groups)
        rng.shuffle(names)

        splits: dict[str, list[Source]] = {"train": [], "val": [], "test": []}
        totals = {"train": 0, "val": 0, "test": 0}
        total_samples = sum(s.count for s in sources)
        want = {
            "test": total_samples * test_frac,
            "val": total_samples * val_frac,
        }

        for name in names:
            members = groups[name]
            size = sum(s.count for s in members)
            # Fill test, then val, then everything else trains. Groups that only
            # exist once (e.g. "live_me") must stay in train or the model never
            # learns the owner's voice.
            if name.startswith("live_") or name == "noise_only":
                target = "train"
            elif totals["test"] < want["test"]:
                target = "test"
            elif totals["val"] < want["val"]:
                target = "val"
            else:
                target = "train"
            splits[target].extend(members)
            totals[target] += size

        # Real recordings are the most valuable evaluation data there is, so
        # hold a slice of them out rather than training on all of it.
        splits = self._holdout_live(splits, seed)
        return splits

    def _holdout_live(self, splits: dict[str, list[Source]], seed: int) -> dict:
        live = [s for s in splits["train"] if s.group.startswith("live_")]
        if len(live) < 40:
            return splits

        rng = np.random.default_rng(seed + 1)
        idx = rng.permutation(len(live))
        n_test = max(10, int(len(live) * 0.12))
        n_val = max(10, int(len(live) * 0.12))

        move_test = {id(live[i]) for i in idx[:n_test]}
        move_val = {id(live[i]) for i in idx[n_test:n_test + n_val]}

        keep = []
        for source in splits["train"]:
            if id(source) in move_test:
                source.augmentations = 0  # evaluate on the real clip only
                splits["test"].append(source)
            elif id(source) in move_val:
                source.augmentations = 0
                splits["val"].append(source)
            else:
                keep.append(source)
        splits["train"] = keep
        return splits

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _load_source_audio(self, source: Source) -> Optional[np.ndarray]:
        try:
            if source.kind == "synthetic":
                audio = source.audio
            elif source.kind == "npy":
                audio = np.load(source.path)
            else:
                audio, sr = sf.read(str(source.path), dtype="float32", always_2d=False)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != self.sr:
                    return None
        except Exception as exc:
            logger.warning("Could not read %s: %s", source.path, exc)
            return None

        return pad_or_trim(np.asarray(audio, dtype=np.float32), self.n_samples)

    def build_split(self, name: str, sources: list[Source], ctx=None) -> dict:
        """Write one split straight into memory-mapped arrays."""
        total = sum(s.count for s in sources)
        if total == 0:
            return {"total": 0, "positive": 0}

        x_path = self.processed_dir / f"X_{name}.npy"
        y_path = self.processed_dir / f"y_{name}.npy"

        shape = (total, self.n_frames, self.n_mels, 1)
        features = np.lib.format.open_memmap(
            x_path, mode="w+", dtype=np.float32, shape=shape
        )
        labels = np.zeros(total, dtype=np.int32)

        written = 0
        for i, source in enumerate(sources):
            if ctx is not None:
                ctx.check_cancelled()

            audio = self._load_source_audio(source)
            if audio is None:
                continue

            variants = [audio]
            if source.augmentations:
                variants.extend(
                    self.augmentor.generate_augmented_batch(
                        audio, n=source.augmentations, is_positive=source.label == 1
                    )
                )

            for variant in variants:
                if written >= total:
                    break
                features[written] = self.frontend.model_input(variant)
                labels[written] = source.label
                written += 1

            if ctx is not None and (i % 25 == 0 or i == len(sources) - 1):
                ctx.progress(
                    (i + 1) / len(sources),
                    f"features:{name}",
                    f"{name}: {written}/{total} samples",
                )

        features.flush()
        del features

        # The estimate is an upper bound (unreadable sources are skipped), so
        # trim to what was actually written.
        if written < total:
            trimmed = np.load(x_path, mmap_mode="r")[:written]
            np.save(x_path, trimmed)
            labels = labels[:written]

        np.save(y_path, labels)

        stats = {
            "total": int(written),
            "positive": int(labels.sum()),
            "negative": int(written - labels.sum()),
            "shape": [written, self.n_frames, self.n_mels, 1],
        }
        if ctx:
            ctx.log(
                f"{name}: {stats['total']} samples "
                f"({stats['positive']} positive / {stats['negative']} negative)"
            )
        return stats

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def build(self, ctx=None, rebuild_noise: bool = True) -> dict:
        """Full build from whatever sources exist. Safe to re-run."""
        if ctx:
            ctx.progress(0.02, "noise", "Preparing the background-noise corpus")

        if rebuild_noise and self.repo is not None:
            self.noise.rebuild_from_repository(self.repo)
            self.augmentor.noise._cache.clear()

        noise_stats = self.noise.stats()
        if ctx:
            ctx.log(
                f"Noise corpus: {noise_stats['files']} files, "
                f"{noise_stats['total_duration_s']}s of real background audio"
            )
            if noise_stats["files"] == 0:
                ctx.log(
                    "WARNING: no background audio. Record a 'Music & TV' session "
                    "or the model will stay blind to music."
                )
            ctx.progress(0.05, "sources", "Collecting sources")

        sources = self.collect_sources(ctx)
        if not sources:
            raise RuntimeError(
                "No training sources found. Generate synthetic data or record clips first."
            )

        splits = self.assign_splits(sources)
        if ctx:
            ctx.log(
                f"{len(sources)} sources -> "
                + ", ".join(f"{k}: {sum(s.count for s in v)}" for k, v in splits.items())
            )

        stats = {}
        weights = {"train": 0.70, "val": 0.12, "test": 0.12}
        base = 0.08
        for name in ("train", "val", "test"):
            if ctx:
                ctx.progress(base, f"features:{name}", f"Extracting {name} features")
            stats[name] = self.build_split(name, splits[name], ctx)
            base += weights[name]

        summary = {
            "splits": stats,
            "noise": noise_stats,
            "frontend": self.frontend.spec,
            "sources": len(sources),
        }
        (self.processed_dir / "dataset_info.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

        if ctx:
            train = stats["train"]
            ratio = train["negative"] / max(train["positive"], 1)
            ctx.log(f"Train balance: {ratio:.2f} negatives per positive")
            ctx.progress(1.0, "done", "Dataset ready")

        return summary

    # -- synthesis ---------------------------------------------------------

    async def synthesize(self, ctx=None) -> dict:
        """Regenerate the TTS corpus (needed when the wake word changes)."""
        from data_generator.synthesizer import WakeWordSynthesizer

        if ctx:
            ctx.log(f"Synthesizing speech for '{self.config['wake_word']['phrase']}'")
        synthesizer = WakeWordSynthesizer(self.config_path)
        return await synthesizer.generate_all()

    async def build_full_dataset(self, ctx=None) -> dict:
        """Synthesize, then build. Used by the wake-word change wizard."""
        synth = await self.synthesize(ctx)
        return {"synthesis": synth, "dataset": self.build(ctx)}
