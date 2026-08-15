"""Shared application state.

One detector, one repository, one job runner, one config -- created lazily and
shared by every request handler and socket event.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from data_store import ClipRepository
from engine.detector import WakeWordDetector
from jobs import JobRunner, get_runner
from utils.audio_utils import load_config, save_config
from utils.logger import get_logger

logger = get_logger("dashboard.state")


class AppState:
    """Container for everything the API layer needs."""

    def __init__(self, config_path: str = "config.yaml", model_path: Optional[str] = None):
        self.config_path = config_path
        self.config = load_config(config_path)
        self.model_path = model_path

        self._repo: Optional[ClipRepository] = None
        self._detector: Optional[WakeWordDetector] = None
        self._lock = threading.RLock()

        self.runner: JobRunner = get_runner()
        self.socketio = None  # set by create_app

    # -- lazily constructed singletons -------------------------------------

    @property
    def repo(self) -> ClipRepository:
        with self._lock:
            if self._repo is None:
                db_path = Path(self.config["paths"]["data_dir"]) / "live" / "metadata.db"
                self._repo = ClipRepository(db_path, wake_word=self.wake_word)
            return self._repo

    @property
    def detector(self) -> WakeWordDetector:
        with self._lock:
            if self._detector is None:
                self._detector = WakeWordDetector(
                    config_path=self.config_path,
                    model_path=self.model_path,
                    repo=self.repo,
                )
            return self._detector

    @property
    def has_detector(self) -> bool:
        return self._detector is not None

    @property
    def wake_word(self) -> str:
        return self.config["wake_word"]["phrase"]

    @property
    def models_dir(self) -> Path:
        return Path(self.config["paths"]["models_dir"])

    @property
    def data_dir(self) -> Path:
        return Path(self.config["paths"]["data_dir"])

    # -- config ------------------------------------------------------------

    def reload_config(self) -> dict:
        self.config = load_config(self.config_path)
        return self.config

    def update_config(self, patch: dict) -> dict:
        """Deep-merge a patch into config.yaml and apply what can be live-applied."""
        def merge(base: dict, changes: dict) -> dict:
            for key, value in changes.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    merge(base[key], value)
                else:
                    base[key] = value
            return base

        merge(self.config, patch)
        save_config(self.config, self.config_path)

        if self._detector is not None:
            self._apply_live(patch)
        return self.config

    def _apply_live(self, patch: dict) -> None:
        """Push the settings that can change without a restart."""
        det = self._detector
        ww = patch.get("wake_word", {})
        if "sensitivity" in ww:
            det.set_threshold(float(ww["sensitivity"]))
        for attr, key in (
            ("raw_threshold", "raw_sensitivity"),
            ("release_threshold", "release_threshold"),
            ("refractory_period", "refractory_period"),
        ):
            if key in ww:
                setattr(det, attr, float(ww[key]))
        if "consecutive_hits" in ww:
            det.consecutive_required = max(1, int(ww["consecutive_hits"]))

        vad = patch.get("vad", {})
        if "enabled" in vad:
            det.gate.enabled = bool(vad["enabled"])
        if "min_rms_dbfs" in vad:
            det.gate.min_rms_dbfs = float(vad["min_rms_dbfs"])

        runtime = patch.get("runtime", {})
        if "deploy_mode" in runtime:
            det.set_deploy_mode(bool(runtime["deploy_mode"]))
        if "capture" in runtime and "enabled" in runtime["capture"]:
            det.set_capture_enabled(bool(runtime["capture"]["enabled"]))
        adaptive = runtime.get("adaptive_threshold", {})
        if "enabled" in adaptive:
            det._adaptive_enabled = bool(adaptive["enabled"])

    # -- shutdown ----------------------------------------------------------

    def shutdown(self) -> None:
        with self._lock:
            if self._detector is not None:
                try:
                    self._detector.stop()
                except Exception:
                    logger.debug("Detector stop failed", exc_info=True)
            if self._repo is not None:
                try:
                    self._repo.close()
                except Exception:
                    logger.debug("Repo close failed", exc_info=True)


_STATE: Optional[AppState] = None


def init_state(config_path: str = "config.yaml", model_path: Optional[str] = None) -> AppState:
    global _STATE
    _STATE = AppState(config_path, model_path)
    return _STATE


def get_state() -> AppState:
    if _STATE is None:
        raise RuntimeError("AppState not initialised; call init_state() first")
    return _STATE
