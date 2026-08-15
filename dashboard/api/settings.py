"""Settings: config editing, wake-word changes, resets, diagnostics."""

from __future__ import annotations

import platform
import shutil
import sys
import time
from pathlib import Path

from flask import Blueprint, jsonify, request

from dashboard.state import get_state
from utils.logger import get_logger

logger = get_logger("api.settings")

bp = Blueprint("settings", __name__, url_prefix="/api/settings")


@bp.get("")
def read_config():
    state = get_state()
    return jsonify({
        "config": state.config,
        "config_path": str(Path(state.config_path).resolve()),
    })


@bp.patch("")
def patch_config():
    """Deep-merge a partial config and live-apply what can be applied."""
    patch = request.get_json(silent=True) or {}
    if not patch:
        return jsonify({"error": "empty patch"}), 400

    state = get_state()
    try:
        config = state.update_config(patch)
    except Exception as exc:
        logger.exception("Config update failed")
        return jsonify({"error": str(exc)}), 400

    restart_keys = {"audio", "features", "runtime", "server", "model"}
    return jsonify({
        "config": config,
        "restart_required": bool(restart_keys & set(patch)),
    })


@bp.post("/wake-word")
def change_wake_word():
    """Point the project at a new phrase.

    The existing model and dataset are for the old phrase, so this archives
    them rather than deleting them, and reports what has to be regenerated.
    """
    body = request.get_json(silent=True) or {}
    phrase = (body.get("phrase") or "").strip().lower()

    if not phrase:
        return jsonify({"error": "phrase is required"}), 400
    if not all(c.isalpha() or c.isspace() for c in phrase):
        return jsonify({"error": "phrase must be letters and spaces only"}), 400
    if not 3 <= len(phrase) <= 24:
        return jsonify({"error": "phrase must be 3-24 characters"}), 400

    state = get_state()
    previous = state.wake_word
    if phrase == previous:
        return jsonify({"phrase": phrase, "unchanged": True})

    if state.has_detector and state.detector._running:
        state.detector.stop()

    archived = []
    if body.get("archive", True):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        archive_dir = state.data_dir / "_archive" / f"{previous}-{stamp}"
        archive_dir.mkdir(parents=True, exist_ok=True)

        for source in (
            state.models_dir / "wake_word.onnx",
            state.models_dir / "wake_word.frontend.json",
            state.models_dir / "best_model.pt",
            state.models_dir / "optimal_threshold.json",
        ):
            if source.exists():
                shutil.move(str(source), str(archive_dir / source.name))
                archived.append(source.name)

        for folder in ("positive", "negative", "processed"):
            path = state.data_dir / folder
            if path.exists() and any(path.iterdir()):
                shutil.move(str(path), str(archive_dir / folder))
                archived.append(f"{folder}/")

    state.update_config({"wake_word": {"phrase": phrase}})

    return jsonify({
        "phrase": phrase,
        "previous": previous,
        "archived": archived,
        "next_steps": [
            "Run 'Generate speech + build dataset' on the Train page",
            f"Record real clips of '{phrase}' on the Record page",
            "Train, then activate the new model on the Models page",
        ],
        "note": (
            f"Your recorded clips of '{previous}' are kept. Relabel them as "
            f"hard_negative so the new model learns not to fire on the old word."
        ),
    })


@bp.get("/diagnostics")
def diagnostics():
    """Everything worth knowing when something is not working."""
    import numpy
    import onnxruntime as ort

    state = get_state()
    info: dict = {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()}",
        "numpy": numpy.__version__,
        "onnxruntime": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "config_path": str(Path(state.config_path).resolve()),
        "project_root": str(Path.cwd()),
    }

    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        info["torch"] = None

    # The GPU execution provider being *listed* does not mean it loads.
    info["gpu_inference_usable"] = _probe_provider("CUDAExecutionProvider", state)
    info["directml_usable"] = _probe_provider("DmlExecutionProvider", state)

    model = state.models_dir / "wake_word.onnx"
    info["model_present"] = model.exists()
    if model.exists():
        info["model_size_kb"] = round(model.stat().st_size / 1024, 1)
        info["frontend_spec_present"] = model.with_suffix(".frontend.json").exists()

    info["clips"] = state.repo.stats()

    try:
        import psutil

        info["cpu_cores"] = psutil.cpu_count(logical=True)
        info["memory_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except ImportError:
        pass

    return jsonify(info)


def _probe_provider(provider: str, state) -> dict:
    """Actually try to create a session on ``provider`` and report the truth."""
    import onnxruntime as ort

    if provider not in ort.get_available_providers():
        return {"available": False, "usable": False, "reason": "provider not installed"}

    model = state.models_dir / "wake_word.onnx"
    if not model.exists():
        return {"available": True, "usable": None, "reason": "no model to test with"}

    try:
        session = ort.InferenceSession(str(model), providers=[provider, "CPUExecutionProvider"])
        active = session.get_providers()[0]
        if active == provider:
            return {"available": True, "usable": True}
        return {
            "available": True,
            "usable": False,
            "reason": (
                f"{provider} is installed but failed to load and fell back to "
                f"{active}. Usually a CUDA/cuDNN version mismatch between "
                f"onnxruntime-gpu and the installed CUDA runtime."
            ),
        }
    except Exception as exc:
        return {"available": True, "usable": False, "reason": str(exc)}


@bp.post("/reset")
def reset():
    """Targeted resets. Each one names exactly what it removes."""
    body = request.get_json(silent=True) or {}
    what = body.get("what")
    state = get_state()

    if what == "detection_stats":
        if state.has_detector:
            state.detector.events.reset_stats()
        return jsonify({"reset": "detection_stats"})

    if what == "dataset":
        processed = state.data_dir / "processed"
        removed = 0
        for path in processed.glob("*.npy"):
            path.unlink()
            removed += 1
        (processed / "dataset_info.json").unlink(missing_ok=True)
        return jsonify({"reset": "dataset", "files_removed": removed})

    if what == "labels":
        if not body.get("confirm"):
            return jsonify({
                "error": "This clears every review decision on every clip. "
                         "Send confirm=true to proceed."
            }), 400
        result = state.repo.bulk_set_label(
            [c["clip_id"] for c in state.repo.query(limit=1_000_000)["items"]],
            "unreviewed", label_source="reset",
        )
        return jsonify({"reset": "labels", **result})

    return jsonify({
        "error": "unknown reset target",
        "options": ["detection_stats", "dataset", "labels"],
    }), 400
