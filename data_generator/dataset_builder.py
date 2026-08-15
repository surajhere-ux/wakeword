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
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from data_generator.augmentor import AudioAugmentor
from data_generator.noise_corpus import NoiseCorpus
from data_store import ClipRepository
from jobs.runner import JobCancelled
from utils.audio_utils import Frontend, frontend_from_config, load_config, pad_or_trim
from utils.logger import get_logger

logger = get_logger("data_gen.builder")


@dataclass(eq=False)
class Source:
    """One piece of source audio and how many variants to make from it.

    ``weight`` is a relative share, not a count. Augmentation counts are
    assigned later by :meth:`DatasetBuilder.balance`, which has to see every
    source before it can hit a target class ratio.
    """

    path: Optional[Path]
    label: int
    group: str
    weight: float = 1.0
    augmentations: int = 0
    kind: str = "npy"           # npy | wav | synthetic
    audio: Optional[np.ndarray] = field(default=None, repr=False)
    #: Where this source's window starts, in samples. Real recordings are all
    #: longer than one window; taking the first 1.5 s of a positive whose word
    #: arrives late produces a positive containing no wake word.
    offset: int = 0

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
        # A long negative recording is tiled into windows rather than cropped.
        # Capped so one ten-minute session cannot drown out everything else.
        self.max_negative_windows = int(gen_cfg.get("max_negative_windows", 8))

        configured = gen_cfg.get("workers", "auto")
        if configured == "auto":
            # Leave a couple of cores for the UI and the detector.
            configured = max(1, (os.cpu_count() or 4) - 2)
        self.workers = max(1, int(configured))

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
            for path in files:
                parts = path.stem.split("_")
                group = f"tts_{parts[1]}" if len(parts) > 1 else "tts_unknown"
                sources.append(Source(path, label, group, weight=1.0, kind="npy"))
            if ctx:
                ctx.log(f"{len(files)} synthetic {folder} samples")

        if self.repo is not None:
            sources.extend(self._collect_repository_sources(ctx))

        noise_only = self.augmentor.noise_only_samples(self.noise_only_count, self.n_samples)
        for audio in noise_only:
            sources.append(
                Source(None, 0, "noise_only", weight=0.0, kind="synthetic", audio=audio)
            )
        if noise_only and ctx:
            ctx.log(f"{len(noise_only)} noise-only negatives (music is never the wake word)")

        return self.balance(sources, ctx)

    def _collect_repository_sources(self, ctx=None) -> list[Source]:
        """Real recordings, grouped by contributor so no speaker spans splits.

        Every recording is longer than the model's 1.5 s window, so each one
        has to be cropped somewhere. Where depends on the label, and getting it
        wrong on a positive inverts its meaning -- see
        :mod:`data_generator.windowing`.
        """
        from data_generator.windowing import negative_windows

        clips = self.repo.training_clips(wake_word=self.config["wake_word"]["phrase"])
        self._locate_positives([c for c in clips if c["label"] == "wake_word"], ctx)

        sources: list[Source] = []
        counts = {"wake_word": 0, "hard_negative": 0, "background": 0}
        negative_windows_made = 0
        guessed = 0

        for clip in clips:
            path = self.repo.resolve_path(clip["audio_path"])
            if not path.exists():
                continue

            label = clip["target"]
            counts[clip["label"]] = counts.get(clip["label"], 0) + 1
            group = f"live_{clip.get('contributor') or 'me'}"

            # Real recordings are scarce next to tens of thousands of synthetic
            # samples, so they carry more weight and get augmented harder. They
            # are also the only audio from the room this will actually run in.
            if clip["label"] == "wake_word":
                weight = 3.0
            elif clip["label"] == "background":
                weight = 1.5
            else:
                weight = 2.0

            if label == 1:
                # One window, on the word.
                offset = int(round((clip.get("window_offset_s") or 0.0) * self.sr))
                if clip.get("window_source") == "energy":
                    guessed += 1
                sources.append(
                    Source(path, label, group, weight=weight, kind="wav", offset=offset)
                )
                continue

            # Nothing in a negative is the wake word, so every window across it
            # is a valid negative. Recorded negatives have a median duration of
            # 3.5 s against a 1.5 s window, so truncating threw away more than
            # half of the most valuable audio there is: the actual room.
            # duration_s is null on clips recorded before it was stored; the
            # header is cheap and being wrong here silently costs windows.
            n_audio = int(round((clip.get("duration_s") or 0.0) * self.sr))
            if n_audio <= 0:
                try:
                    n_audio = sf.info(str(path)).frames
                except Exception:
                    n_audio = self.n_samples
            offsets = negative_windows(
                n_audio, self.n_samples, max_windows=self.max_negative_windows
            )
            # Split the weight, or one long clip would outweigh a dozen short
            # ones purely for being long.
            share = weight / len(offsets)
            for offset in offsets:
                sources.append(
                    Source(path, label, group, weight=share, kind="wav", offset=offset)
                )
            negative_windows_made += len(offsets)

        if ctx:
            ctx.log(
                f"Recorded clips — wake_word: {counts['wake_word']}, "
                f"hard_negative: {counts['hard_negative']}, "
                f"background: {counts['background']}"
            )
            negatives = counts["hard_negative"] + counts["background"]
            if negatives:
                ctx.log(
                    f"{negative_windows_made} windows from {negatives} negative "
                    f"clips ({negative_windows_made / negatives:.1f}x more real "
                    f"negative audio than cropping to the first 1.5s)"
                )
            if guessed:
                ctx.log(
                    f"{guessed} wake-word clips could not be located by the model "
                    f"— the loudest part was used instead. Check them in Review "
                    f"data (filter: needs checking) if results look off."
                )
        return sources

    def _locate_positives(self, clips: list[dict], ctx=None) -> None:
        """Find the wake word inside each positive clip, once, and cache it."""
        from data_generator.windowing import WakeWordLocator

        pending = [c for c in clips if c.get("window_offset_s") is None]
        if not pending:
            return

        model_path = Path(self.config["paths"]["models_dir"]) / "wake_word.onnx"
        locator = WakeWordLocator(model_path, self.frontend.spec, self.sr)

        if ctx:
            if locator.available:
                ctx.log(
                    f"Locating the wake word inside {len(pending)} recordings "
                    f"using the current model"
                )
            else:
                ctx.log(
                    f"No model to locate the wake word with "
                    f"({locator.unavailable_reason}); using the loudest part of "
                    f"each clip. Rebuild after the first training run to improve it."
                )

        result = locator.locate_clips(self.repo, pending, ctx)
        # Refresh the cached values we just wrote.
        for clip in clips:
            if clip.get("window_offset_s") is None:
                stored = self.repo.get_clip(clip["clip_id"])
                if stored:
                    clip.update({
                        "window_offset_s": stored["window_offset_s"],
                        "window_source": stored["window_source"],
                        "window_score": stored["window_score"],
                    })

        if ctx:
            ctx.log(
                f"Located: {result['model']} by model, {result['energy']} by "
                f"loudness, {result['short']} too short to need it"
            )

    # ------------------------------------------------------------------
    # Class balance
    # ------------------------------------------------------------------

    def balance(self, sources: list[Source], ctx=None) -> list[Source]:
        """Assign augmentation counts to hit the target negative:positive ratio.

        The previous build produced 26.5k positives against 15.3k negatives --
        1.7 positives for every negative -- because positives were augmented
        10x and negatives 5x. A detector trained where the wake word is the
        *common* case learns to say yes, which is precisely the failure mode
        here. An always-on detector wants the opposite skew.
        """
        target_ratio = float(self.config["training"].get("target_neg_pos_ratio", 3.0))
        budget = int(self.config["data_generation"].get("max_samples", 70_000))

        positives = [s for s in sources if s.label == 1]
        negatives = [s for s in sources if s.label == 0 and s.weight > 0]
        fixed = [s for s in sources if s.label == 0 and s.weight <= 0]

        if not positives or not negatives:
            for source in sources:
                source.augmentations = self.aug_per_sample
            return sources

        fixed_count = len(fixed)
        want_positive = budget / (1.0 + target_ratio)
        want_negative = max(0.0, budget - want_positive - fixed_count)

        # With few source recordings, spending the whole budget would mean
        # hundreds of near-identical variants of the same clip -- slow to build
        # and no more informative than a few. Cap it, and let the ratio be met
        # by scaling the other class down instead.
        cap = int(self.config["data_generation"].get("max_augmentations_per_source", 40))

        self._distribute(positives, want_positive, cap)
        self._distribute(negatives, want_negative, cap)

        # Re-check the ratio after capping and trim the over-represented side.
        total_pos = sum(s.count for s in positives)
        total_neg = sum(s.count for s in negatives) + fixed_count
        if total_pos and total_neg / total_pos > target_ratio * 1.1:
            self._distribute(negatives, max(0.0, total_pos * target_ratio - fixed_count), cap)
        elif total_neg and total_pos > total_neg / max(target_ratio, 0.1):
            self._distribute(positives, total_neg / target_ratio, cap)

        total_pos = sum(s.count for s in positives)
        total_neg = sum(s.count for s in negatives) + fixed_count

        if ctx:
            ctx.log(
                f"Balanced to {total_neg / max(total_pos, 1):.1f} negatives per "
                f"positive ({total_pos:,} positive / {total_neg:,} negative)"
            )
        logger.info(
            "Balance: %d positive / %d negative (target ratio %.1f)",
            total_pos, total_neg, target_ratio,
        )
        return sources

    @staticmethod
    def _distribute(sources: list[Source], target_total: float, cap: int = 40) -> None:
        """Share ``target_total`` samples across sources by relative weight."""
        total_weight = sum(s.weight for s in sources) or 1.0
        for source in sources:
            share = target_total * source.weight / total_weight
            # Every source contributes its original, so augmentations is one less.
            source.augmentations = max(0, min(cap, int(round(share)) - 1))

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
        """Hold out real recordings for evaluation, **by file**.

        Selecting individual sources would split one recording across train and
        test now that a long negative contributes several overlapping windows.
        Half a window of the same audio on both sides of the split is leakage,
        and it makes the test score look better than the detector is.
        """
        live = [s for s in splits["train"] if s.group.startswith("live_")]
        if len(live) < 40:
            return splits

        by_file: dict[str, list[Source]] = {}
        for source in live:
            by_file.setdefault(str(source.path), []).append(source)

        files = sorted(by_file)
        if len(files) < 20:
            return splits

        rng = np.random.default_rng(seed + 1)
        order = rng.permutation(len(files))
        n_test = max(5, int(len(files) * 0.12))
        n_val = max(5, int(len(files) * 0.12))

        test_files = {files[i] for i in order[:n_test]}
        val_files = {files[i] for i in order[n_test:n_test + n_val]}

        keep = []
        for source in splits["train"]:
            path = str(source.path)
            if source.group.startswith("live_") and path in test_files:
                source.augmentations = 0  # evaluate on the real clip only
                splits["test"].append(source)
            elif source.group.startswith("live_") and path in val_files:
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

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if source.offset:
            audio = audio[source.offset:]
        return pad_or_trim(audio, self.n_samples)

    def _render(self, source: Source) -> Optional[np.ndarray]:
        """Every variant of one source, as ``(n, frames, mels, 1)`` features."""
        audio = self._load_source_audio(source)
        if audio is None:
            return None

        variants = [audio]
        if source.augmentations:
            variants.extend(
                self.augmentor.generate_augmented_batch(
                    audio, n=source.augmentations, is_positive=source.label == 1
                )
            )
        return np.stack([self.frontend.model_input(v) for v in variants])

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

        def store(source: Source, rendered: Optional[np.ndarray]) -> None:
            nonlocal written
            if rendered is None:
                return
            room = min(len(rendered), total - written)
            if room <= 0:
                return
            features[written:written + room] = rendered[:room]
            labels[written:written + room] = source.label
            written += room

        def report(done: int) -> None:
            if ctx is not None and (done % 25 == 0 or done == len(sources)):
                ctx.progress(
                    done / len(sources),
                    f"features:{name}",
                    f"{name}: {written:,}/{total:,} samples",
                )

        if self.workers > 1:
            remaining = self._build_parallel(sources, store, report, ctx)
            if remaining:
                logger.info("Finishing %d sources serially", len(remaining))
                self._build_serial(remaining, store, report, ctx, offset=len(sources) - len(remaining))
        else:
            self._build_serial(sources, store, report, ctx)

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

    def _build_serial(self, sources, store, report, ctx, offset: int = 0) -> None:
        for i, source in enumerate(sources):
            if ctx is not None:
                ctx.check_cancelled()
            try:
                store(source, self._render(source))
            except Exception as exc:
                logger.warning("Rendering %s failed: %s", source.path, exc)
            report(offset + i + 1)

    def _build_parallel(self, sources, store, report, ctx) -> list[Source]:
        """Render sources across processes; returns whatever was not rendered.

        Augmentation and feature extraction are pure per-source work, so this
        scales nearly linearly. The parent does all the writing, so the
        memory-mapped file has a single writer.

        A process pool cannot always start -- a frozen executable, a restricted
        environment, or a ``__main__`` that cannot be re-imported under Windows
        spawn will all break it. Rather than failing the build, the unrendered
        remainder is handed back to be finished serially.
        """
        from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, as_completed

        done = 0
        # Tracked by index: Source holds a NumPy array, so equality-based
        # membership would compare arrays and blow up.
        outstanding = set(range(len(sources)))

        try:
            with ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_worker_init,
                initargs=(self.config_path,),
            ) as executor:
                # Chunked so cancellation takes effect promptly and the
                # in-flight result memory stays bounded.
                chunk_size = max(self.workers * 4, 32)

                for start in range(0, len(sources), chunk_size):
                    if ctx is not None:
                        ctx.check_cancelled()

                    futures = {
                        executor.submit(_worker_render, sources[i]): i
                        for i in range(start, min(start + chunk_size, len(sources)))
                    }
                    for future in as_completed(futures):
                        index = futures[future]
                        try:
                            store(sources[index], future.result())
                        except Exception as exc:
                            logger.warning(
                                "Rendering %s failed: %s", sources[index].path, exc
                            )
                        outstanding.discard(index)
                        done += 1
                        report(done)

        except JobCancelled:
            raise
        except (BrokenExecutor, OSError, RuntimeError, ImportError) as exc:
            logger.warning(
                "Worker processes unavailable (%s); falling back to a serial build",
                type(exc).__name__,
            )

        return [sources[i] for i in sorted(outstanding)]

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


# ---------------------------------------------------------------------------
# Worker-process entry points
#
# Each worker builds its own front-end and augmentor once, then renders
# sources on demand. Module-level so they are picklable on Windows spawn.
# ---------------------------------------------------------------------------

_WORKER: Optional["DatasetBuilder"] = None


def _worker_init(config_path: str) -> None:
    global _WORKER
    from utils.runtime import configure_threads

    # Each worker gets one BLAS thread; the parallelism is across processes.
    configure_threads(1)
    _WORKER = DatasetBuilder(config_path, repo=None)


def _worker_render(source: Source) -> Optional[np.ndarray]:
    return _WORKER._render(source)
