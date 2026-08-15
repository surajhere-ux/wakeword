"""Real-time wake word detection.

Pipeline per 80 ms frame:

1. Read a chunk from the microphone.
2. Gate on energy/VAD -- silence never reaches the model.
3. Update the rolling mel buffer (only the new frames are computed).
4. Run ONNX inference.
5. Smooth, then run the trigger state machine.

Three things changed from the first version and they matter:

**CPU.** ONNX Runtime defaults to one intra-op thread per core with spin-wait
busy loops between calls, which is what pinned the machine at ~60%. The session
is now explicitly single-threaded with spinning disabled.

**Latency.** Detection used to fire only *after* the score fell back below 0.2,
i.e. after the user stopped talking, and it reported the post-utterance score
(hence log lines reading ``confidence: 0.033 | smoothed: 0.999``). It now fires
on the rising edge and reports the peak.

**Dead config.** ``raw_sensitivity``, ``release_threshold``, ``consecutive_hits``
and ``min_rms_dbfs`` were all present in config.yaml and read by nothing.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import onnxruntime as ort

from data_store import ClipRepository
from engine.audio_stream import AudioStream
from engine.capture import RollingCapture
from engine.event_handler import EventHandler
from engine.feature_extractor import StreamingFeatureExtractor
from engine.vad import VoiceGate
from utils.audio_utils import (
    FRONTEND_V1,
    frontend_from_config,
    load_config,
    load_frontend_spec,
)
from utils.logger import get_logger

logger = get_logger("engine.detector")

try:
    import psutil

    _PROCESS = psutil.Process()
    _CORES = psutil.cpu_count(logical=True) or 1
except Exception:  # pragma: no cover - psutil is optional
    psutil = None
    _PROCESS = None
    _CORES = 1


class WakeWordDetector:
    """Always-on wake word detector."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        model_path: Optional[str] = None,
        repo: Optional[ClipRepository] = None,
        deploy_mode: Optional[bool] = None,
    ):
        self.config_path = config_path
        self.config = load_config(config_path)

        ww = self.config["wake_word"]
        audio_cfg = self.config["audio"]
        runtime = self.config.get("runtime", {})

        self.phrase: str = ww["phrase"]
        self.threshold: float = float(ww["sensitivity"])
        self.raw_threshold: float = float(ww.get("raw_sensitivity", 0.5))
        self.release_threshold: float = float(ww.get("release_threshold", 0.3))
        self.consecutive_required: int = max(1, int(ww.get("consecutive_hits", 2)))
        self.refractory_period: float = float(ww.get("refractory_period", 1.5))
        self.smoothing_window: int = int(ww.get("smoothing_window", 4))

        self.deploy_mode: bool = (
            bool(runtime.get("deploy_mode", False)) if deploy_mode is None else deploy_mode
        )

        # -- audio ---------------------------------------------------------
        self.chunk_samples = int(
            audio_cfg["sample_rate"] * audio_cfg["chunk_duration_ms"] / 1000
        )
        self.audio = AudioStream(
            sample_rate=audio_cfg["sample_rate"],
            channels=audio_cfg["channels"],
            chunk_samples=self.chunk_samples,
            device=audio_cfg["device"],
        )

        # -- model + front-end ---------------------------------------------
        models_dir = Path(self.config["paths"]["models_dir"])
        self._model_path = model_path or str(models_dir / "wake_word.onnx")
        self._spec = self._resolve_frontend_spec()
        self.features = StreamingFeatureExtractor(spec=self._spec)

        self._session: Optional[ort.InferenceSession] = None
        self._input_name: Optional[str] = None
        self._provider: str = "not loaded"
        #: Set when a requested GPU provider silently fell back to CPU, so the
        #: UI can say why instead of just showing "CPUExecutionProvider".
        self._provider_fallback: Optional[dict] = None
        self._output_is_probability = True

        if ww.get("use_optimal_threshold", True):
            self._apply_optimal_threshold(models_dir)

        # -- gating, events, capture ---------------------------------------
        self.gate = VoiceGate(self.config, sample_rate=audio_cfg["sample_rate"])
        self.events = EventHandler(webhook_url=runtime.get("webhook_url"))

        self.repo = repo
        self.capture: Optional[RollingCapture] = None
        cap_cfg = runtime.get("capture", {})
        self._capture_cfg = cap_cfg
        self._capture_enabled = bool(cap_cfg.get("enabled", True)) and not self.deploy_mode

        adaptive = runtime.get("adaptive_threshold", {})
        self._adaptive_enabled = bool(adaptive.get("enabled", False))
        self._adaptive_max_boost = float(adaptive.get("max_boost", 0.15))

        # -- runtime state -------------------------------------------------
        self._running = False
        self._paused = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()

        self._ema_score = 0.0
        self._raw_score = 0.0
        self._hits = 0
        self._armed = True
        self._peak = 0.0
        self._last_detection_time = 0.0
        self._inference_ms = 0.0
        self._frames_processed = 0
        self._frames_skipped = 0
        self._started_at = 0.0

        self._in_candidate = False
        self._candidate_peak = 0.0
        self._score_trace: list[float] = []
        self.collection_state = {"active": False, "session_id": "", "prompt": "", "label": ""}

        self.on_frame_callback: Optional[Callable[[], None]] = None
        self._listeners = 0

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _resolve_frontend_spec(self) -> dict:
        """Use the spec the active model was trained with, not today's config.

        A model exported before the PCEN front-end existed still expects raw
        log-mel dB. Swapping the front-end under it would silently destroy
        accuracy, so the spec travels with the model as a sidecar file.
        """
        sidecar = Path(self._model_path).with_suffix(".frontend.json")
        spec = load_frontend_spec(sidecar)
        if spec is not None:
            logger.info("Front-end spec v%s loaded from %s", spec.get("version"), sidecar.name)
            return spec

        if Path(self._model_path).exists():
            logger.warning(
                "%s has no front-end spec; assuming the legacy v1 log-mel front-end. "
                "Retrain and re-export to use PCEN.",
                Path(self._model_path).name,
            )
            return dict(FRONTEND_V1)

        return frontend_from_config(self.config)

    def _apply_optimal_threshold(self, models_dir: Path) -> None:
        """Use the threshold the evaluation actually measured.

        models/optimal_threshold.json was written by every training run and
        read by nothing; the detector ran at the config default instead.
        """
        path = models_dir / "optimal_threshold.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        value = data.get("optimal_threshold")
        if isinstance(value, (int, float)) and 0.0 < value < 1.0:
            self.threshold = float(value)
            logger.info(
                "Using measured optimal threshold %.4f (AUC %.4f)",
                self.threshold, data.get("auc", float("nan")),
            )

    def _session_options(self) -> ort.SessionOptions:
        runtime = self.config.get("runtime", {})
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(runtime.get("intra_op_threads", 1))
        opts.inter_op_num_threads = int(runtime.get("inter_op_threads", 1))
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if runtime.get("disable_spinning", True):
            # Without this the thread pool busy-waits between inferences and
            # burns whole cores while the room is silent.
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        return opts

    def _providers(self) -> list:
        choice = str(self.config.get("runtime", {}).get("provider", "cpu")).lower()
        available = set(ort.get_available_providers())

        if choice != "cpu":
            # The GPU provider DLLs are loaded lazily and fail silently if their
            # CUDA libraries are not on the search path. Point the loader at the
            # ones PyTorch already ships before the session is created.
            from utils.gpu import register_cuda_libraries

            register_cuda_libraries()

        if choice == "cuda" and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if choice == "directml" and "DmlExecutionProvider" in available:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        if choice == "auto":
            for name in ("CUDAExecutionProvider", "DmlExecutionProvider"):
                if name in available:
                    return [name, "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _load_model(self) -> None:
        if not Path(self._model_path).exists():
            raise FileNotFoundError(
                f"No model at {self._model_path}. Train and export one first."
            )

        logger.info("Loading %s", self._model_path)
        self._session = ort.InferenceSession(
            self._model_path, sess_options=self._session_options(),
            providers=self._providers(),
        )
        self._input_name = self._session.get_inputs()[0].name

        # ort.get_device() reports "GPU" whenever the GPU build is installed,
        # even when the CUDA EP failed to load its DLLs. Only the session's
        # own provider list tells the truth.
        active = self._session.get_providers()
        self._provider = active[0]
        requested = self._providers()[0]
        self._provider_fallback = None
        if requested != self._provider:
            from utils.gpu import probe

            detail = probe(requested, self._model_path)
            self._provider_fallback = {
                "requested": requested,
                "active": self._provider,
                "reason": detail.get("reason"),
                "fix": detail.get("fix"),
            }
            logger.warning(
                "%s was requested but is not usable; running on %s. %s",
                requested, self._provider, detail.get("reason", ""),
            )
        logger.info("Model ready (provider: %s)", self._provider)

        meta = self._session.get_modelmeta().custom_metadata_map or {}
        self._output_is_probability = meta.get("output", "probability") != "logit"

    def reload_model(self, model_path: Optional[str] = None) -> dict:
        """Swap in a different model without restarting the process."""
        with self._lock:
            was_running = self._running
        if was_running:
            self.stop()

        if model_path:
            self._model_path = model_path
        self._spec = self._resolve_frontend_spec()
        self.features = StreamingFeatureExtractor(spec=self._spec)
        self._apply_optimal_threshold(Path(self.config["paths"]["models_dir"]))

        if was_running:
            self.start()
        return {"model": self._model_path, "frontend_version": self._spec.get("version")}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _infer(self, features: np.ndarray) -> float:
        batch = features[np.newaxis, ...]
        t0 = time.perf_counter()
        output = self._session.run(None, {self._input_name: batch})
        self._inference_ms = (time.perf_counter() - t0) * 1000.0

        score = float(np.asarray(output[0]).reshape(-1)[0])
        if not self._output_is_probability:
            score = 1.0 / (1.0 + np.exp(-score))
        return score

    @property
    def effective_threshold(self) -> float:
        """Threshold after any adaptive noise boost."""
        if not self._adaptive_enabled:
            return self.threshold
        # -60 dBFS is a quiet room; -30 is loud. Scale the boost across that.
        excess = max(0.0, self.gate.noise_floor_dbfs + 60.0) / 30.0
        boost = min(self._adaptive_max_boost, self._adaptive_max_boost * excess)
        return min(0.99, self.threshold + boost)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _detection_loop(self) -> None:
        logger.info("Listening for '%s' (threshold %.3f)", self.phrase, self.threshold)
        alpha = 2.0 / (self.smoothing_window + 1)

        while self._running:
            chunk = self.audio.read(timeout=0.5)
            if chunk is None:
                continue

            if self._paused:
                continue

            if self.capture is not None:
                self.capture.push_audio(chunk)

            # Silence never reaches the model: fewer false accepts, less CPU.
            if not self.gate.accept(chunk):
                self._frames_skipped += 1
                self._decay(alpha)
                self._notify()
                continue

            self.features.push_audio(chunk)
            self._frames_processed += 1

            if not self.features.is_buffer_full:
                continue

            self._raw_score = self._infer(self.features.get_features())
            self._ema_score = alpha * self._raw_score + (1 - alpha) * self._ema_score

            self._update_trigger_state()
            if self._capture_enabled:
                self._update_capture_state()
            self._notify()

    def _decay(self, alpha: float) -> None:
        """Let the smoothed score fall during gated silence so it re-arms."""
        self._raw_score = 0.0
        self._ema_score *= 1.0 - alpha
        if self._ema_score < self.release_threshold:
            self._armed = True
            self._hits = 0

    def _update_trigger_state(self) -> None:
        """Rising-edge trigger with hysteresis and a refractory window."""
        threshold = self.effective_threshold
        now = time.time()

        above = self._ema_score >= threshold and self._raw_score >= self.raw_threshold
        self._hits = self._hits + 1 if above else 0
        self._peak = max(self._peak, self._ema_score)

        if self._armed and self._hits >= self.consecutive_required:
            if now - self._last_detection_time > self.refractory_period:
                self.events.on_detection(
                    confidence=self._raw_score,
                    smoothed_confidence=self._ema_score,
                    peak=max(self._peak, self._ema_score),
                    threshold=threshold,
                )
                self._last_detection_time = now
            self._armed = False
            self._hits = 0

        # Re-arm only once the score has genuinely fallen away.
        if not self._armed and self._ema_score < self.release_threshold:
            self._armed = True
            self._peak = 0.0

    def _update_capture_state(self) -> None:
        """Collect clips worth reviewing: triggers, near misses, and ambience."""
        cfg = self._capture_cfg
        enter = float(cfg.get("candidate_enter", 0.30))
        exit_ = float(cfg.get("candidate_exit", 0.20))
        near_miss = float(cfg.get("near_miss_threshold", 0.45))

        if self._ema_score > enter:
            self._in_candidate = True
            self._candidate_peak = max(self._candidate_peak, self._ema_score)
            if len(self._score_trace) < 200:
                self._score_trace.append(round(self._ema_score, 3))
            return

        if self._in_candidate and self._ema_score < exit_:
            peak = self._candidate_peak
            if peak >= self.effective_threshold:
                kind = "triggered"
            elif peak >= near_miss:
                kind = "near_miss"
            else:
                kind = None

            if kind:
                self._queue_capture(kind, peak, self._score_trace)

            self._in_candidate = False
            self._candidate_peak = 0.0
            self._score_trace = []
            return

        if not self._in_candidate:
            rate = float(cfg.get("background_sample_rate", 0.001))
            if rate > 0 and np.random.random() < rate:
                self._queue_capture("background_sample", self._ema_score, [])

    def _queue_capture(self, kind: str, peak: float, trace: list) -> None:
        if self.capture is None:
            return
        meta = {
            "candidate_type": kind,
            "raw_peak_score": peak,
            "smoothed_peak_score": peak,
            "threshold": self.effective_threshold,
            "score_trace": list(trace),
        }
        if self.collection_state.get("active"):
            meta["session_id"] = self.collection_state.get("session_id", "")
            meta["prompt"] = self.collection_state.get("prompt", "")
            meta["source"] = "guided_recording"
            if self.collection_state.get("label"):
                meta["label"] = self.collection_state["label"]
                meta["label_source"] = "prompt"
        self.capture.trigger_capture(meta)

    def _notify(self) -> None:
        """Only build the status payload when something is actually listening."""
        if self._listeners > 0 and self.on_frame_callback is not None:
            try:
                self.on_frame_callback()
            except Exception:
                logger.debug("Frame callback raised", exc_info=True)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._running:
                logger.warning("Detector already running")
                return

            self._load_model()

            if self._capture_enabled and self.capture is None:
                if self.repo is None:
                    self.repo = ClipRepository(wake_word=self.phrase)
                cfg = self._capture_cfg
                self.capture = RollingCapture(
                    repo=self.repo,
                    sample_rate=self.config["audio"]["sample_rate"],
                    pre_seconds=float(cfg.get("pre_seconds", 2.0)),
                    post_seconds=float(cfg.get("post_seconds", 1.5)),
                    max_clips_per_minute=int(cfg.get("max_clips_per_minute", 6)),
                )

            self.audio.start()
            self._running = True
            self._paused = False
            self._started_at = time.time()

            self._thread = threading.Thread(
                target=self._detection_loop, name="wake-detector", daemon=True
            )
            self._thread.start()

        logger.info(
            "Detector active | threshold %.3f | raw %.2f | release %.2f | "
            "hits %d | refractory %.1fs | deploy=%s",
            self.threshold, self.raw_threshold, self.release_threshold,
            self.consecutive_required, self.refractory_period, self.deploy_mode,
        )

    def stop(self) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False

        self.audio.stop()
        if self.capture is not None:
            self.capture.stop()
            self.capture = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

        self.features.reset()
        self.gate.reset()
        self._ema_score = 0.0
        self._raw_score = 0.0
        self._armed = True
        self._hits = 0
        logger.info("Detector stopped")

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    # -- runtime controls --------------------------------------------------

    def set_threshold(self, value: float) -> float:
        self.threshold = max(0.05, min(0.99, float(value)))
        logger.info("Threshold set to %.3f", self.threshold)
        return self.threshold

    def set_device(self, device: Optional[int]) -> None:
        was_running = self._running
        if was_running:
            self.stop()
        self.audio.device = device
        self.config["audio"]["device"] = device
        if was_running:
            self.start()

    def set_capture_enabled(self, enabled: bool) -> bool:
        self._capture_enabled = bool(enabled) and not self.deploy_mode
        return self._capture_enabled

    def set_deploy_mode(self, enabled: bool) -> bool:
        """Deploy mode: no telemetry, no auto-capture, minimum CPU."""
        self.deploy_mode = bool(enabled)
        if self.deploy_mode:
            self._capture_enabled = False
            if self.capture is not None:
                self.capture.stop()
                self.capture = None
        else:
            self._capture_enabled = bool(self._capture_cfg.get("enabled", True))
        return self.deploy_mode

    def add_listener(self) -> int:
        self._listeners += 1
        return self._listeners

    def remove_listener(self) -> int:
        self._listeners = max(0, self._listeners - 1)
        return self._listeners

    # -- status ------------------------------------------------------------

    def get_status(self) -> dict:
        # psutil reports percent of *one* core, so on a 16-core machine it can
        # legitimately read 400. Shown on its own that looks like the detector
        # is eating the computer, so the share of the whole machine goes out
        # alongside it and is what the interface leads with.
        cpu = cpu_machine = None
        if _PROCESS is not None:
            try:
                cpu = round(_PROCESS.cpu_percent(interval=None), 1)
                cpu_machine = round(cpu / _CORES, 1)
            except Exception:
                cpu = cpu_machine = None

        return {
            "is_running": self._running,
            "is_paused": self._paused,
            "phrase": self.phrase,
            "confidence": round(self._raw_score, 4),
            "smoothed": round(self._ema_score, 4),
            "threshold": round(self.threshold, 4),
            "effective_threshold": round(self.effective_threshold, 4),
            "armed": self._armed,
            "inference_ms": round(self._inference_ms, 2),
            "frames_processed": self._frames_processed,
            "frames_skipped": self._frames_skipped,
            "uptime_s": round(time.time() - self._started_at, 1) if self._running else 0.0,
            "provider": self._provider,
            "provider_fallback": self._provider_fallback,
            "frontend_version": self._spec.get("version"),
            "model_path": self._model_path,
            "deploy_mode": self.deploy_mode,
            "capture_enabled": self._capture_enabled,
            "capture": self.capture.stats if self.capture else None,
            "vad": self.gate.status(),
            "cpu_percent": cpu,
            "cpu_percent_machine": cpu_machine,
            "cpu_cores": _CORES,
            "detections": self.events.stats,
            "recent_detections": self.events.recent_detections[-10:],
        }

    def get_spectrogram(self, max_frames: int = 64) -> list:
        """Downsampled spectrogram for the UI, reusing the inference mel."""
        try:
            return self.features.get_display_mel(max_frames=max_frames).tolist()
        except Exception:
            return []

    # -- CLI ---------------------------------------------------------------

    def run_cli(self) -> None:
        """Blocking foreground run. Ctrl+C to stop."""
        self.start()
        try:
            while self._running:
                time.sleep(0.2)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.stop()
