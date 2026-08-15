"""
Pluggable event handler system for wake word detections.
Currently configured for detect-only (logging), but extensible
for sounds, notifications, webhooks, and script execution.
"""

import time
from typing import Callable, List
from utils.logger import get_logger

logger = get_logger("engine.events")


class DetectionEvent:
    """Represents a single wake word detection event."""
    
    def __init__(self, timestamp: float, confidence: float, smoothed_confidence: float):
        self.timestamp = timestamp
        self.confidence = confidence
        self.smoothed_confidence = smoothed_confidence
        self.time_str = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
    
    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "confidence": round(self.confidence, 4),
            "smoothed_confidence": round(self.smoothed_confidence, 4),
            "time_str": self.time_str,
        }


class EventHandler:
    """
    Manages detection events and dispatches to registered callbacks.
    Currently: log-only. Extensible for future actions.
    """

    def __init__(self):
        self._callbacks: List[Callable] = []
        self._detection_log: List[DetectionEvent] = []
        self._false_positives: int = 0
        self._total_detections: int = 0
        
        # Register default log handler
        self.register(self._log_detection)

    def register(self, callback: Callable):
        """Register a callback function for detection events."""
        self._callbacks.append(callback)

    def on_detection(self, confidence: float, smoothed_confidence: float):
        """Called when a wake word is detected."""
        event = DetectionEvent(
            timestamp=time.time(),
            confidence=confidence,
            smoothed_confidence=smoothed_confidence,
        )
        
        self._detection_log.append(event)
        self._total_detections += 1
        
        for cb in self._callbacks:
            try:
                cb(event)
            except Exception as e:
                logger.error(f"Event handler callback error: {e}")

    def mark_false_positive(self):
        """Mark the last detection as a false positive."""
        self._false_positives += 1
        logger.info(f"[yellow]Marked false positive (total FP: {self._false_positives})")

    @property
    def false_positive_rate(self) -> float:
        """Current false positive rate."""
        if self._total_detections == 0:
            return 0.0
        return self._false_positives / self._total_detections

    @property
    def stats(self) -> dict:
        return {
            "total_detections": self._total_detections,
            "false_positives": self._false_positives,
            "fp_rate": round(self.false_positive_rate, 4),
        }

    @property
    def recent_detections(self) -> list:
        """Get the last 50 detection events."""
        return [e.to_dict() for e in self._detection_log[-50:]]

    @staticmethod
    def _log_detection(event: DetectionEvent):
        """Default handler: log the detection."""
        logger.info(
            f"WAKE WORD DETECTED | "
            f"confidence: {event.confidence:.3f} | "
            f"smoothed: {event.smoothed_confidence:.3f} | "
            f"time: {event.time_str}"
        )
