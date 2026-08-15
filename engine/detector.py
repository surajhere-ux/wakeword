"""
Core wake word detection engine.
Streams audio from the microphone, extracts features, runs ONNX inference,
applies smoothing, and fires detection events.
"""

import time
import threading
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import Optional, Callable

from engine.audio_stream import AudioStream
from engine.feature_extractor import StreamingFeatureExtractor
from engine.event_handler import EventHandler
from engine.capture import RollingCapture
from utils.audio_utils import load_config
from utils.logger import get_logger

logger = get_logger("engine.detector")


class WakeWordDetector:
    """
    Always-on wake word detector with ONNX inference.
    
    Pipeline per audio frame:
      1. Push audio chunk to circular buffer
      2. Extract mel spectrogram from buffer
      3. Run ONNX model inference (~5ms on CPU)
      4. Apply exponential moving average smoothing
      5. Check if smoothed score exceeds threshold for K consecutive frames
      6. Fire detection event (with refractory cooldown)
    """

    def __init__(self, config_path: str = "config.yaml", model_path: str = None):
        self.config = load_config(config_path)
        self.config_path = config_path
        
        ww_cfg = self.config["wake_word"]
        audio_cfg = self.config["audio"]
        
        self.threshold = ww_cfg["sensitivity"]
        self.refractory_period = ww_cfg["refractory_period"]
        self.smoothing_window = ww_cfg["smoothing_window"]
        self.consecutive_required = ww_cfg["consecutive_hits"]
        
        # Audio stream
        chunk_samples = int(audio_cfg["sample_rate"] * audio_cfg["chunk_duration_ms"] / 1000)
        self.audio = AudioStream(
            sample_rate=audio_cfg["sample_rate"],
            channels=audio_cfg["channels"],
            chunk_samples=chunk_samples,
            device=audio_cfg["device"],
        )
        
        # Feature extractor
        self.features = StreamingFeatureExtractor(config_path)
        
        # Event handler
        self.events = EventHandler()
        
        # Rolling Capture for active learning
        self.capture = RollingCapture(
            sample_rate=audio_cfg["sample_rate"],
            pre_seconds=2.0,
            post_seconds=1.5
        )
        
        # ONNX model
        if model_path is None:
            model_path = str(Path(self.config["paths"]["models_dir"]) / "wake_word.onnx")
        
        self._model_path = model_path
        self._session: Optional[ort.InferenceSession] = None
        self._input_name: Optional[str] = None
        
        # State
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._ema_score = 0.0
        self._detection_active = False
        self._detection_peak = 0.0
        self._detection_start = 0.0
        self._last_detection_time = 0.0
        self._current_confidence = 0.0
        self._current_smoothed = 0.0
        self._inference_time_ms = 0.0
        self._frames_processed = 0
        
        # Capture logic state
        self._in_candidate_region = False
        self._candidate_peak = 0.0
        self._score_trace = []
        self.collection_state = {"active": False, "session_id": "", "prompt": "", "label": ""}
        
        # Dashboard data callback (set by dashboard)
        self.on_frame_callback: Optional[Callable] = None

    def _load_model(self):
        """Load the ONNX model."""
        logger.info(f"Loading ONNX model from {self._model_path}")
        
        providers = ["CPUExecutionProvider"]
        # Try GPU if available
        if ort.get_device() == "GPU":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        
        self._session = ort.InferenceSession(self._model_path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        
        provider_used = self._session.get_providers()[0]
        logger.info(f"Model loaded (provider: {provider_used})")

    def _infer(self, mel_features: np.ndarray) -> float:
        """Run a single inference and return the confidence score."""
        # Add batch dimension: (1, T, F, 1)
        input_data = mel_features[np.newaxis, ...].astype(np.float32)
        
        t0 = time.perf_counter()
        output = self._session.run(None, {self._input_name: input_data})
        self._inference_time_ms = (time.perf_counter() - t0) * 1000
        
        return float(output[0][0][0])

    def _detection_loop(self):
        """Main detection loop running in a background thread."""
        logger.info("Detection loop started — listening...")
        
        alpha = 2.0 / (self.smoothing_window + 1)  # EMA smoothing factor
        
        while self._running:
            chunk = self.audio.read(timeout=0.5)
            if chunk is None:
                continue
            
            # Push audio to feature extractor
            self.features.push_audio(chunk)
            self._frames_processed += 1
            
            # Push audio to capture buffer
            self.capture.push_audio(chunk)
            
            # Wait until buffer is full before inference
            if not self.features.is_buffer_full:
                continue
            
            # Extract features & run inference
            mel = self.features.get_features()
            raw_score = self._infer(mel)
            
            # EMA smoothing
            self._ema_score = alpha * raw_score + (1 - alpha) * self._ema_score
            self._current_confidence = raw_score
            self._current_smoothed = self._ema_score
            
            # Active learning: candidate tracking
            if self._ema_score > 0.3:
                self._in_candidate_region = True
                self._candidate_peak = max(self._candidate_peak, self._ema_score)
                self._score_trace.append(round(self._ema_score, 3))
            elif self._in_candidate_region and self._ema_score < 0.2:
                # End of candidate region, decide if we should capture
                if self._candidate_peak >= self.threshold:
                    c_type = "triggered"
                elif self._candidate_peak >= 0.45:
                    c_type = "near_miss"
                else:
                    c_type = "low_score"
                
                if c_type in ["triggered", "near_miss"]:
                    meta = {
                        "candidate_type": c_type,
                        "smoothed_peak_score": self._candidate_peak,
                        "raw_peak_score": self._candidate_peak,
                        "threshold": self.threshold,
                        "score_trace": self._score_trace,
                    }
                    if self.collection_state.get("active"):
                        meta["session_id"] = self.collection_state.get("session_id", "")
                        meta["notes"] = f"Prompt: {self.collection_state.get('prompt', '')}"
                        if self.collection_state.get("label"):
                            meta["label"] = self.collection_state["label"]
                    self.capture.trigger_capture(meta)
                
                self._in_candidate_region = False
                self._candidate_peak = 0.0
                self._score_trace = []
            
            # Random background sampling (approx 1 in 1000 frames)
            if not self._in_candidate_region and np.random.rand() < 0.001:
                meta = {
                    "candidate_type": "background_sample",
                    "smoothed_peak_score": self._ema_score,
                    "threshold": self.threshold,
                    "score_trace": [round(self._ema_score, 3)]
                }
                if self.collection_state.get("active"):
                    meta["session_id"] = self.collection_state.get("session_id", "")
                    meta["notes"] = f"Prompt: {self.collection_state.get('prompt', '')}"
                    if self.collection_state.get("label"):
                        meta["label"] = self.collection_state["label"]
                self.capture.trigger_capture(meta)
            
            # Runtime Decision State Machine (Hysteresis Tracking)
            now = time.time()
            
            if not self._detection_active:
                if self._ema_score >= self.threshold:
                    self._detection_active = True
                    self._detection_peak = self._ema_score
                    self._detection_start = now
            else:
                self._detection_peak = max(self._detection_peak, self._ema_score)
                # Hysteresis lower bound: end candidate region when score drops below 0.2
                if self._ema_score < 0.2:
                    self._detection_active = False
                    
                    # Temporal verification: check duration of the candidate region
                    duration = now - self._detection_start
                    # Candidate must be long enough (e.g. >100ms) to reject transient noise
                    if duration >= 0.1 and now - self._last_detection_time > self.refractory_period:
                        self.events.on_detection(raw_score, self._detection_peak)
                        self._last_detection_time = now
            
            # Notify dashboard if callback registered
            if self.on_frame_callback is not None:
                try:
                    self.on_frame_callback(self.get_status())
                except Exception:
                    pass

    def start(self):
        """Start the always-on detector."""
        if self._running:
            logger.warning("Detector already running")
            return
        
        self._load_model()
        self.audio.start()
        self._running = True
        
        self._thread = threading.Thread(target=self._detection_loop, daemon=True)
        self._thread.start()
        
        logger.info(f"Wake word detector active - listening for '{self.config['wake_word']['phrase']}'")
        logger.info(f"   Threshold: {self.threshold} | Smoothing: {self.smoothing_window} | "
                     f"Consecutive: {self.consecutive_required} | Refractory: {self.refractory_period}s")

    def stop(self):
        """Stop the detector."""
        self._running = False
        self.audio.stop()
        self.capture.stop()
        if self._thread is not None:
            self._thread.join(timeout=3)
        logger.info("Detector stopped")

    def set_threshold(self, value: float):
        """Update detection threshold at runtime."""
        self.threshold = max(0.0, min(1.0, value))
        logger.info(f"Threshold updated to {self.threshold:.3f}")

    def get_status(self) -> dict:
        """Get current detector status for the dashboard."""
        return {
            "confidence": round(self._current_confidence, 4),
            "smoothed": round(self._current_smoothed, 4),
            "threshold": self.threshold,
            "inference_ms": round(self._inference_time_ms, 2),
            "frames_processed": self._frames_processed,
            "is_running": self._running,
            "detections": self.events.stats,
            "recent_detections": self.events.recent_detections[-10:],
        }

    def run_cli(self):
        """Run the detector in CLI mode (blocking)."""
        self.start()
        try:
            logger.info("[dim]Press Ctrl+C to stop")
            while self._running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            logger.info("\n[yellow]Interrupted by user")
        finally:
            self.stop()
