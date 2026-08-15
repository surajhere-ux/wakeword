"""Detection events and the actions they fire.

Log-only by default. A webhook URL in ``config.yaml`` turns a detection into an
HTTP POST, which is how this detector drives a downstream assistant.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Callable, List, Optional

from utils.logger import get_logger

logger = get_logger("engine.events")


class DetectionEvent:
    """A single wake word detection."""

    def __init__(self, timestamp: float, confidence: float, smoothed_confidence: float,
                 peak: float = 0.0, threshold: float = 0.0):
        self.timestamp = timestamp
        self.confidence = confidence
        self.smoothed_confidence = smoothed_confidence
        self.peak = peak
        self.threshold = threshold
        self.time_str = time.strftime("%H:%M:%S", time.localtime(timestamp))
        self.marked_false_positive = False

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "confidence": round(self.confidence, 4),
            "smoothed_confidence": round(self.smoothed_confidence, 4),
            "peak": round(self.peak, 4),
            "threshold": round(self.threshold, 4),
            "time_str": self.time_str,
            "false_positive": self.marked_false_positive,
        }


class EventHandler:
    """Dispatches detections to registered callbacks and tracks statistics."""

    def __init__(self, webhook_url: Optional[str] = None):
        self._callbacks: List[Callable[[DetectionEvent], None]] = [self._log_detection]
        self._detection_log: List[DetectionEvent] = []
        self._false_positives = 0
        self._total_detections = 0
        self.webhook_url = webhook_url

        if webhook_url:
            self._callbacks.append(self._post_webhook)

    def register(self, callback: Callable[[DetectionEvent], None]) -> None:
        self._callbacks.append(callback)

    def on_detection(self, confidence: float, smoothed_confidence: float,
                     peak: float = 0.0, threshold: float = 0.0) -> DetectionEvent:
        event = DetectionEvent(
            timestamp=time.time(),
            confidence=confidence,
            smoothed_confidence=smoothed_confidence,
            peak=peak or smoothed_confidence,
            threshold=threshold,
        )

        self._detection_log.append(event)
        if len(self._detection_log) > 500:
            del self._detection_log[:-500]
        self._total_detections += 1

        for cb in self._callbacks:
            try:
                cb(event)
            except Exception as exc:
                logger.error("Event callback failed: %s", exc)
        return event

    def mark_false_positive(self) -> dict:
        """Mark the most recent detection as a false accept.

        Counted only when there is an unmarked detection to attribute it to.
        Incrementing unconditionally meant a second click on "Wrong trigger",
        or a click with nothing detected yet, inflated the count -- and the
        session panel could end up reporting more wrong triggers than
        triggers.
        """
        if not self._detection_log or self._detection_log[-1].marked_false_positive:
            return self.stats

        self._detection_log[-1].marked_false_positive = True
        self._false_positives += 1
        logger.info("Marked false positive (total: %d)", self._false_positives)
        return self.stats

    def reset_stats(self) -> None:
        self._detection_log.clear()
        self._false_positives = 0
        self._total_detections = 0

    @property
    def false_positive_rate(self) -> float:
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
        return [e.to_dict() for e in self._detection_log[-50:]]

    # -- built-in handlers -------------------------------------------------

    @staticmethod
    def _log_detection(event: DetectionEvent) -> None:
        logger.info(
            "WAKE WORD DETECTED | peak: %.3f | raw: %.3f | threshold: %.3f | %s",
            event.peak, event.confidence, event.threshold, event.time_str,
        )

    def _post_webhook(self, event: DetectionEvent) -> None:
        """Fire-and-forget POST so a slow endpoint never stalls detection."""

        def _send() -> None:
            try:
                payload = json.dumps(event.to_dict()).encode("utf-8")
                request = urllib.request.Request(
                    self.webhook_url, data=payload,
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(request, timeout=3).close()
            except Exception as exc:
                logger.warning("Webhook POST failed: %s", exc)

        threading.Thread(target=_send, daemon=True).start()
