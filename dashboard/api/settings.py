"""Settings: config editing, wake-word changes, resets, diagnostics."""

from __future__ import annotations

import platform
import shutil
import subprocess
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
    from utils.gpu import probe

    model_file = state.models_dir / "wake_word.onnx"
    info["gpu_inference_usable"] = probe("CUDAExecutionProvider", model_file)
    info["directml_usable"] = probe("DmlExecutionProvider", model_file)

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


@bp.get("/gpu")
def gpu():
    """Whether the GPU is genuinely usable, separately for training and detection.

    These are different stacks. PyTorch can be running happily on CUDA while
    ONNX Runtime silently falls back to the processor, which is exactly the
    state this reports on.
    """
    from utils.gpu import diagnose

    state = get_state()
    report = diagnose(state.models_dir / "wake_word.onnx")
    report["configured_provider"] = state.config.get("runtime", {}).get("provider", "cpu")
    return jsonify(report)


@bp.post("/gpu/repair")
def gpu_repair():
    """Install the onnxruntime build that matches the installed CUDA.

    Runs as a job because it is a ~215 MB download, and it needs a restart
    afterwards: the old provider DLLs are already loaded into this process.
    """
    from utils.gpu import diagnose

    state = get_state()
    report = diagnose(state.models_dir / "wake_word.onnx")
    fix = (report.get("cuda") or {}).get("fix")
    if not fix:
        return jsonify({
            "error": "Nothing to repair — no version mismatch was detected.",
            "report": report,
        }), 400

    package = fix["package"]

    def handler(ctx):
        ctx.log(fix["summary"])
        ctx.log(f"Installing {package} (~{fix['download_mb']} MB)")
        ctx.progress(0.1, "download", "Downloading")

        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--force-reinstall", package],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        for line in (result.stdout or "").splitlines()[-12:]:
            ctx.log(line)
        if result.returncode != 0:
            raise RuntimeError(
                (result.stderr or result.stdout or "pip failed").strip()[-800:]
            )

        ctx.progress(1.0, "done", "Installed")
        ctx.log("Restart Pepper for this to take effect — the old GPU libraries "
                "are already loaded into the running process.")
        return {"package": package, "restart_required": True}

    state.runner.register("gpu_repair", handler)
    job = state.runner.submit("gpu_repair", "Install matching GPU runtime", exclusive=False)
    return jsonify(job.to_dict())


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
