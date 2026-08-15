"""Model versions.

Training used to overwrite ``wake_word.onnx`` in place, so a run that made
things worse destroyed the model that worked. Every export now becomes an
immutable, dated version that can be compared and rolled back to; the active
model is a copy promoted out of the registry.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Optional

from utils.audio_utils import load_config
from utils.logger import get_logger

logger = get_logger("model.registry")

INDEX_FILE = "index.json"


class ModelRegistry:
    """Stores trained models with their metrics under ``models/registry/``."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.models_dir = Path(self.config["paths"]["models_dir"])
        self.registry_dir = self.models_dir / "registry"
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.registry_dir / INDEX_FILE

    # -- index -------------------------------------------------------------

    def _read_index(self) -> list[dict]:
        if not self.index_path.exists():
            return []
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except ValueError:
            return []

    def _write_index(self, entries: list[dict]) -> None:
        self.index_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    # -- publishing --------------------------------------------------------

    def add(self, onnx_path: str | Path, name: Optional[str] = None,
            metrics: Optional[dict] = None, notes: str = "",
            dataset_info: Optional[dict] = None) -> dict:
        """Copy a freshly exported model into the registry."""
        onnx_path = Path(onnx_path)
        if not onnx_path.exists():
            raise FileNotFoundError(onnx_path)

        version_id = time.strftime("%Y%m%d-%H%M%S")
        name = name or f"{self.config['wake_word']['phrase']}-{version_id}"
        target_dir = self.registry_dir / version_id
        target_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(onnx_path, target_dir / "model.onnx")

        # The front-end spec must keep the *model's* basename, or nothing can
        # find it: the detector and the evaluator both look for
        # "<model>.frontend.json" beside the model. Copying it under the
        # exporter's basename silently left the spec unfindable, and a
        # PCEN-trained model then ran on raw log-mel dB -- which scores zero
        # on everything without erroring.
        spec = onnx_path.with_suffix(".frontend.json")
        if spec.exists():
            shutil.copy2(spec, target_dir / "model.frontend.json")

        for extra in (
            self.models_dir / "best_model.pt",
            self.models_dir / "evaluation.json",
            self.models_dir / "training_history.json",
            self.models_dir / "optimal_threshold.json",
        ):
            if extra.exists():
                shutil.copy2(extra, target_dir / extra.name)

        entry = {
            "id": version_id,
            "name": name,
            "created_at": time.time(),
            "created_str": time.strftime("%Y-%m-%d %H:%M"),
            "wake_word": self.config["wake_word"]["phrase"],
            "path": str(target_dir / "model.onnx"),
            "size_kb": round((target_dir / "model.onnx").stat().st_size / 1024, 1),
            "metrics": metrics or {},
            "dataset": dataset_info or {},
            "notes": notes,
            "active": False,
        }

        entries = self._read_index()
        entries.insert(0, entry)
        self._write_index(entries)
        logger.info("Registered model %s", version_id)
        return entry

    # -- querying ----------------------------------------------------------

    def list(self) -> list[dict]:
        active = self.active_id()
        entries = self._read_index()
        for entry in entries:
            entry["active"] = entry["id"] == active
            entry["exists"] = Path(entry["path"]).exists()
        return entries

    def get(self, version_id: str) -> Optional[dict]:
        return next((e for e in self.list() if e["id"] == version_id), None)

    def active_id(self) -> Optional[str]:
        marker = self.models_dir / "active_model.json"
        if not marker.exists():
            return None
        try:
            return json.loads(marker.read_text(encoding="utf-8")).get("id")
        except ValueError:
            return None

    # -- promotion ---------------------------------------------------------

    def activate(self, version_id: str) -> dict:
        """Promote a version to be the model the detector loads."""
        entry = self.get(version_id)
        if entry is None:
            raise KeyError(f"No model version {version_id!r}")

        source = Path(entry["path"])
        if not source.exists():
            raise FileNotFoundError(source)

        target = self.models_dir / "wake_word.onnx"
        shutil.copy2(source, target)

        spec = source.with_suffix(".frontend.json")
        if not spec.exists():
            raise FileNotFoundError(
                f"{spec.name} is missing, so there is no way to know which "
                f"features this model expects. Re-export and re-register it."
            )
        shutil.copy2(spec, target.with_suffix(".frontend.json"))

        threshold = source.parent / "optimal_threshold.json"
        if threshold.exists():
            shutil.copy2(threshold, self.models_dir / "optimal_threshold.json")

        (self.models_dir / "active_model.json").write_text(
            json.dumps({"id": version_id, "activated_at": time.time()}, indent=2),
            encoding="utf-8",
        )
        logger.info("Activated model %s", version_id)
        return entry

    def update_metrics(self, version_id: str, metrics: dict) -> Optional[dict]:
        entries = self._read_index()
        for entry in entries:
            if entry["id"] == version_id:
                entry.setdefault("metrics", {}).update(metrics)
                self._write_index(entries)
                return entry
        return None

    def delete(self, version_id: str) -> bool:
        if version_id == self.active_id():
            raise ValueError("Cannot delete the active model; activate another one first")

        entries = self._read_index()
        remaining = [e for e in entries if e["id"] != version_id]
        if len(remaining) == len(entries):
            return False

        shutil.rmtree(self.registry_dir / version_id, ignore_errors=True)
        self._write_index(remaining)
        return True

    def adopt_current(self, notes: str = "Imported from models/ before the registry existed") -> Optional[dict]:
        """Bring an already-deployed model into the registry.

        Without this the model that is currently working would have no version
        to roll back to.
        """
        current = self.models_dir / "wake_word.onnx"
        if not current.exists() or self._read_index():
            return None

        metrics = {}
        evaluation = self.models_dir / "evaluation.json"
        if evaluation.exists():
            try:
                metrics = json.loads(evaluation.read_text(encoding="utf-8"))
            except ValueError:
                pass

        entry = self.add(current, name="baseline", metrics=metrics, notes=notes)
        (self.models_dir / "active_model.json").write_text(
            json.dumps({"id": entry["id"], "activated_at": time.time()}, indent=2),
            encoding="utf-8",
        )
        return entry
