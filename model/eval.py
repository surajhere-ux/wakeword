"""Evaluation that reflects how the detector is actually used.

Accuracy on a balanced test set is close to meaningless for a wake word
detector. What matters is:

* **False accepts per hour** on continuous audio the user never intends as a
  trigger -- music, TV, conversation. This is the number that decides whether
  the detector is livable.
* **Recall** on real recordings of the wake word, ideally over that same noise.

Both are measured by replaying audio through the real streaming pipeline --
the same feature extractor, smoothing and trigger state machine the live
detector uses -- rather than by scoring isolated windows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import onnxruntime as ort
import soundfile as sf

from data_store import ClipRepository
from engine.feature_extractor import StreamingFeatureExtractor
from utils.audio_utils import FRONTEND_V1, load_config, load_frontend_spec
from utils.logger import get_logger

logger = get_logger("model.eval")


@dataclass
class ReplayResult:
    triggers: int
    audio_seconds: float
    peak_scores: list

    @property
    def per_hour(self) -> float:
        hours = self.audio_seconds / 3600.0
        return self.triggers / hours if hours > 0 else 0.0


class StreamingEvaluator:
    """Replays audio through the real detection pipeline."""

    def __init__(self, model_path: str, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.model_path = model_path

        sidecar = Path(model_path).with_suffix(".frontend.json")
        spec = load_frontend_spec(sidecar)
        if spec is None:
            # Guessing here is worse than failing: running a PCEN model on raw
            # log-mel dB produces a detector that never fires, with no error.
            logger.warning(
                "%s has no front-end spec; assuming the legacy v1 front-end. "
                "If this model was trained with PCEN, its scores will be "
                "meaningless.", Path(model_path).name,
            )
            spec = dict(FRONTEND_V1)
        self.spec = spec

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, (Path(model_path).exists() and 4) or 1)
        self.session = ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

        ww = self.config["wake_word"]
        self.smoothing_alpha = 2.0 / (int(ww.get("smoothing_window", 4)) + 1)
        self.release = float(ww.get("release_threshold", 0.3))
        self.consecutive = max(1, int(ww.get("consecutive_hits", 2)))
        self.refractory = float(ww.get("refractory_period", 1.5))

        self.sr = self.spec["sample_rate"]
        self.chunk = int(self.sr * self.config["audio"]["chunk_duration_ms"] / 1000)

    def _scores(self, audio: np.ndarray) -> np.ndarray:
        """Per-frame smoothed scores for a whole recording.

        The clip is preceded by a window of silence. In a live stream audio has
        always been flowing, so the analysis window is already full and the
        smoother already settled when a word arrives. Scoring a bare clip
        instead spends the first ~1.5 s filling the buffer and warming up the
        EMA, during which anything said early is scored against a
        half-empty window -- which made real recordings peak around 0.6-0.8
        instead of the 0.99 they actually reach.
        """
        extractor = StreamingFeatureExtractor(spec=self.spec)
        audio = np.concatenate([
            np.zeros(extractor.n_samples + self.chunk, dtype=np.float32),
            np.asarray(audio, dtype=np.float32),
        ])

        smoothed = []
        ema = 0.0

        for i in range(0, len(audio) - self.chunk + 1, self.chunk):
            extractor.push_audio(audio[i:i + self.chunk])
            if not extractor.is_buffer_full:
                continue
            batch = extractor.get_features()[np.newaxis, ...]
            raw = float(np.asarray(self.session.run(None, {self.input_name: batch})[0]).ravel()[0])
            ema = self.smoothing_alpha * raw + (1 - self.smoothing_alpha) * ema
            smoothed.append(ema)

        return np.asarray(smoothed, dtype=np.float32)

    def replay(self, audio: np.ndarray, threshold: float) -> ReplayResult:
        """Count how many times the trigger state machine would fire."""
        scores = self._scores(audio)
        if scores.size == 0:
            return ReplayResult(0, len(audio) / self.sr, [])

        frame_seconds = self.chunk / self.sr
        refractory_frames = int(self.refractory / frame_seconds)

        triggers = 0
        peaks: list[float] = []
        hits = 0
        armed = True
        cooldown = 0
        peak = 0.0

        for score in scores:
            cooldown = max(0, cooldown - 1)
            peak = max(peak, float(score))
            hits = hits + 1 if score >= threshold else 0

            if armed and hits >= self.consecutive and cooldown == 0:
                triggers += 1
                peaks.append(peak)
                armed = False
                cooldown = refractory_frames
                hits = 0
            if not armed and score < self.release:
                armed = True
                peak = 0.0

        return ReplayResult(triggers, len(audio) / self.sr, peaks)

    # -- file level --------------------------------------------------------

    def replay_file(self, path: str | Path, threshold: float) -> ReplayResult:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != self.sr:
            return ReplayResult(0, 0.0, [])
        return self.replay(audio, threshold)

    def sweep(self, background: Sequence[Path], positives: Sequence[Path],
              thresholds: Optional[Sequence[float]] = None, ctx=None) -> list[dict]:
        """Recall vs false-accepts-per-hour across candidate thresholds.

        Scores are computed once per file and re-thresholded, so the sweep
        costs the same as a single evaluation.
        """
        thresholds = list(thresholds or np.round(np.arange(0.30, 0.96, 0.05), 2))

        background_scores: list[np.ndarray] = []
        background_seconds = 0.0
        for i, path in enumerate(background):
            audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != self.sr:
                continue
            background_scores.append(self._scores(audio))
            background_seconds += len(audio) / sr
            if ctx and i % 5 == 0:
                ctx.progress(
                    0.1 + 0.45 * (i + 1) / max(len(background), 1),
                    "background", f"Background {i + 1}/{len(background)}",
                )

        positive_scores: list[np.ndarray] = []
        for i, path in enumerate(positives):
            audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != self.sr:
                continue
            positive_scores.append(self._scores(audio))
            if ctx and i % 20 == 0:
                ctx.progress(
                    0.55 + 0.4 * (i + 1) / max(len(positives), 1),
                    "positives", f"Wake word clips {i + 1}/{len(positives)}",
                )

        rows = []
        for threshold in thresholds:
            false_accepts = sum(
                self._count_triggers(s, threshold) for s in background_scores
            )
            detected = sum(
                1 for s in positive_scores if s.size and float(s.max()) >= threshold
            )
            hours = background_seconds / 3600.0
            rows.append({
                "threshold": float(threshold),
                "false_accepts": int(false_accepts),
                "false_accepts_per_hour": round(false_accepts / hours, 2) if hours else None,
                "recall": round(detected / len(positive_scores), 4) if positive_scores else None,
                "detected": detected,
                "positives": len(positive_scores),
                "background_hours": round(hours, 3),
            })
        return rows

    def _count_triggers(self, scores: np.ndarray, threshold: float) -> int:
        if scores.size == 0:
            return 0
        frame_seconds = self.chunk / self.sr
        refractory_frames = int(self.refractory / frame_seconds)

        triggers = hits = cooldown = 0
        armed = True
        for score in scores:
            cooldown = max(0, cooldown - 1)
            hits = hits + 1 if score >= threshold else 0
            if armed and hits >= self.consecutive and cooldown == 0:
                triggers += 1
                armed = False
                cooldown = refractory_frames
                hits = 0
            if not armed and score < self.release:
                armed = True
        return triggers


def evaluate_model(model_path: str, repo: ClipRepository, config_path: str = "config.yaml",
                   ctx=None, max_background: int = 120, max_positives: int = 200) -> dict:
    """Real-world scorecard for one model, built from the labelled clips."""
    evaluator = StreamingEvaluator(model_path, config_path)

    background = [
        repo.resolve_path(c["audio_path"])
        for c in repo.query(labels=["background"], limit=max_background)["items"]
    ]
    positives = [
        repo.resolve_path(c["audio_path"])
        for c in repo.query(labels=["wake_word"], limit=max_positives)["items"]
    ]
    background = [p for p in background if p.exists()]
    positives = [p for p in positives if p.exists()]

    if ctx:
        ctx.log(
            f"Replaying {len(background)} background clips and "
            f"{len(positives)} wake-word clips through the streaming pipeline"
        )

    if not background and not positives:
        return {"error": "No labelled clips to evaluate against"}

    rows = evaluator.sweep(background, positives, ctx=ctx)

    # Best operating point: highest recall among thresholds that keep false
    # accepts under one per hour.
    usable = [r for r in rows if (r["false_accepts_per_hour"] or 0) <= 1.0]
    if usable:
        best = max(usable, key=lambda r: (r["recall"] or 0))
    else:
        # No threshold is quiet enough. Recommending the highest recall here
        # would hand back the *most* trigger-happy setting for a model that
        # already fires too much -- so recommend the quietest one instead,
        # breaking ties on recall.
        best = min(
            rows,
            key=lambda r: ((r["false_accepts_per_hour"] or 0), -(r["recall"] or 0)),
        )

    result = {
        "model": model_path,
        "sweep": rows,
        "recommended_threshold": best["threshold"],
        "recall_at_recommended": best["recall"],
        "false_accepts_per_hour": best["false_accepts_per_hour"],
        "meets_target": bool(usable),
        "background_clips": len(background),
        "positive_clips": len(positives),
        "background_hours": best["background_hours"],
    }

    out = Path(model_path).with_suffix(".realworld.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if ctx:
        ctx.log(
            f"Recommended threshold {best['threshold']:.2f} — "
            f"recall {best['recall']}, {best['false_accepts_per_hour']} false accepts/hour"
        )
    return result
