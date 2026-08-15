"""Model registry: versions, comparison, activation, rollback."""

from __future__ import annotations

import json
from pathlib import Path

from flask import Blueprint, jsonify, request, send_file

from dashboard.state import get_state
from model.registry import ModelRegistry
from utils.logger import get_logger

logger = get_logger("api.models")

bp = Blueprint("models", __name__, url_prefix="/api/models")

PLOTS = {
    "history": "training_history.png",
    "roc": "roc_curve.png",
    "confusion": "confusion_matrix.png",
}


def _registry() -> ModelRegistry:
    return ModelRegistry(get_state().config_path)


@bp.get("")
def list_models():
    registry = _registry()
    registry.adopt_current()  # never leave the working model unversioned

    state = get_state()
    current = state.models_dir / "wake_word.onnx"
    active_info = None
    if current.exists():
        try:
            from model.exporter import ModelExporter

            active_info = ModelExporter.get_model_info(str(current))
        except Exception as exc:
            active_info = {"error": str(exc)}

    return jsonify({
        "versions": registry.list(),
        "active_id": registry.active_id(),
        "active_model": active_info,
        "detector_model": state.detector._model_path if state.has_detector else None,
    })


@bp.get("/<version_id>")
def get_model(version_id: str):
    entry = _registry().get(version_id)
    if entry is None:
        return jsonify({"error": "not found"}), 404

    directory = Path(entry["path"]).parent
    for name, filename in (
        ("evaluation", "evaluation.json"),
        ("history", "training_history.json"),
        ("realworld", "model.realworld.json"),
    ):
        path = directory / filename
        if path.exists():
            try:
                entry[name] = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                pass
    return jsonify(entry)


@bp.post("/<version_id>/activate")
def activate(version_id: str):
    state = get_state()
    try:
        entry = _registry().activate(version_id)
    except (KeyError, FileNotFoundError) as exc:
        return jsonify({"error": str(exc)}), 404

    reloaded = None
    if state.has_detector:
        reloaded = state.detector.reload_model(str(state.models_dir / "wake_word.onnx"))

    return jsonify({"activated": entry, "detector": reloaded})


@bp.patch("/<version_id>")
def update(version_id: str):
    body = request.get_json(silent=True) or {}
    registry = _registry()
    entries = registry._read_index()
    for entry in entries:
        if entry["id"] == version_id:
            if "name" in body:
                entry["name"] = body["name"]
            if "notes" in body:
                entry["notes"] = body["notes"]
            registry._write_index(entries)
            return jsonify(entry)
    return jsonify({"error": "not found"}), 404


@bp.delete("/<version_id>")
def delete(version_id: str):
    try:
        ok = _registry().delete(version_id)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    return (jsonify({"deleted": True}), 200) if ok else (jsonify({"error": "not found"}), 404)


@bp.get("/compare")
def compare():
    """Side-by-side metrics for the requested versions."""
    ids = [v for v in (request.args.get("ids") or "").split(",") if v]
    registry = _registry()
    rows = []
    for version_id in ids:
        entry = registry.get(version_id)
        if entry is None:
            continue
        directory = Path(entry["path"]).parent
        realworld = directory / "model.realworld.json"
        rows.append({
            "id": entry["id"],
            "name": entry["name"],
            "created_str": entry["created_str"],
            "size_kb": entry["size_kb"],
            "metrics": entry.get("metrics", {}),
            "realworld": (
                json.loads(realworld.read_text(encoding="utf-8"))
                if realworld.exists() else None
            ),
        })
    return jsonify({"models": rows})


@bp.get("/plots/<name>")
def plot(name: str):
    if name not in PLOTS:
        return jsonify({"error": "unknown plot"}), 404

    state = get_state()
    version_id = request.args.get("version")
    if version_id:
        entry = _registry().get(version_id)
        if entry is None:
            return jsonify({"error": "not found"}), 404
        path = Path(entry["path"]).parent / PLOTS[name]
    else:
        path = state.models_dir / PLOTS[name]

    if not path.exists():
        return jsonify({"error": "plot not generated yet"}), 404
    # Absolute, because send_file resolves relative paths against dashboard/.
    return send_file(str(path.resolve()), mimetype="image/png")


@bp.get("/<version_id>/download")
def download(version_id: str):
    """A self-contained ZIP of this version: model, front-end, and a runner.

    The front end travels with the model deliberately. A bare .onnx runs
    happily against the wrong features and simply never fires.
    """
    from model.bundle import build_bundle

    state = get_state()
    entry = _registry().get(version_id)
    if entry is None:
        return jsonify({"error": "not found"}), 404

    directory = Path(entry["path"]).parent
    threshold = _version_threshold(directory, state)

    realworld = {}
    realworld_path = directory / "model.realworld.json"
    if realworld_path.exists():
        try:
            realworld = json.loads(realworld_path.read_text(encoding="utf-8"))
        except ValueError:
            pass

    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in entry["name"]).strip("-")
    # Absolute: send_file resolves a relative path against the Flask app root
    # (dashboard/), not the working directory the model lives under.
    output = (state.models_dir / "bundles" / f"{safe or 'model'}-{entry['id']}.zip").resolve()

    try:
        result = build_bundle(
            entry["path"], output,
            name=entry["name"],
            wake_word=entry.get("wake_word") or state.wake_word,
            threshold=threshold,
            metrics=entry.get("metrics", {}),
            realworld=realworld,
            notes=entry.get("notes", ""),
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 409

    return send_file(result["path"], as_attachment=True, download_name=output.name)


def _version_threshold(directory: Path, state) -> float:
    """The threshold this version was measured at, not the one in use now."""
    for candidate in (directory / "model.realworld.json", directory / "optimal_threshold.json"):
        if not candidate.exists():
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except ValueError:
            continue
        value = data.get("recommended_threshold", data.get("optimal_threshold"))
        if value is not None:
            return float(value)
    return float(state.config["wake_word"]["sensitivity"])


@bp.post("/threshold/apply")
def apply_threshold():
    """Adopt a threshold chosen from the real-world sweep."""
    body = request.get_json(silent=True) or {}
    value = float(body.get("threshold", 0.7))

    state = get_state()
    state.update_config({"wake_word": {"sensitivity": value}})
    if state.has_detector:
        state.detector.set_threshold(value)

    (state.models_dir / "optimal_threshold.json").write_text(
        json.dumps({"optimal_threshold": value, "source": "manual"}, indent=2),
        encoding="utf-8",
    )
    return jsonify({"threshold": value})
