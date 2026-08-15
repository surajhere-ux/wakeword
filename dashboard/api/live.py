"""Live detection: status, transport controls, thresholds, devices."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from dashboard.state import get_state
from engine.audio_stream import AudioStream
from utils.logger import get_logger

logger = get_logger("api.live")

bp = Blueprint("live", __name__, url_prefix="/api/live")


@bp.get("/status")
def status():
    state = get_state()
    if not state.has_detector:
        return jsonify({
            "is_running": False,
            "phrase": state.wake_word,
            "confidence": 0.0,
            "smoothed": 0.0,
            "threshold": state.config["wake_word"]["sensitivity"],
            "detections": {"total_detections": 0, "false_positives": 0, "fp_rate": 0.0},
            "recent_detections": [],
        })
    return jsonify(state.detector.get_status())


@bp.post("/start")
def start():
    state = get_state()
    try:
        state.detector.start()
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 409
    except Exception as exc:
        logger.exception("Failed to start detector")
        return jsonify({"error": str(exc)}), 500
    return jsonify(state.detector.get_status())


@bp.post("/stop")
def stop():
    state = get_state()
    if state.has_detector:
        state.detector.stop()
    return jsonify({"is_running": False})


@bp.post("/pause")
def pause():
    state = get_state()
    body = request.get_json(silent=True) or {}
    if body.get("paused", True):
        state.detector.pause()
    else:
        state.detector.resume()
    return jsonify({"is_paused": state.detector._paused})


@bp.post("/threshold")
def set_threshold():
    body = request.get_json(silent=True) or {}
    value = float(body.get("value", 0.7))
    state = get_state()
    applied = state.detector.set_threshold(value)
    if body.get("persist"):
        state.update_config({"wake_word": {"sensitivity": applied}})
    return jsonify({"threshold": applied})


@bp.post("/deploy-mode")
def deploy_mode():
    body = request.get_json(silent=True) or {}
    enabled = bool(body.get("enabled", False))
    state = get_state()
    applied = state.detector.set_deploy_mode(enabled)
    state.update_config({"runtime": {"deploy_mode": applied}})
    return jsonify({"deploy_mode": applied})


@bp.post("/capture")
def capture_toggle():
    body = request.get_json(silent=True) or {}
    state = get_state()
    enabled = state.detector.set_capture_enabled(bool(body.get("enabled", True)))
    return jsonify({"capture_enabled": enabled})


@bp.post("/false-positive")
def false_positive():
    """Mark the latest detection wrong, and label its clip in one action."""
    state = get_state()
    stats = state.detector.events.mark_false_positive()

    labelled = None
    recent = state.repo.query(
        candidate_types=["triggered"], labels=["unreviewed"], limit=1
    )["items"]
    if recent:
        state.repo.set_label(recent[0]["clip_id"], "hard_negative", label_source="manual")
        labelled = recent[0]["clip_id"]

    return jsonify({"stats": stats, "labelled_clip": labelled})


@bp.post("/confirm")
def confirm_detection():
    """Confirm the latest detection was right; label its clip as the wake word."""
    state = get_state()
    recent = state.repo.query(
        candidate_types=["triggered"], labels=["unreviewed"], limit=1
    )["items"]
    if not recent:
        return jsonify({"labelled_clip": None})
    state.repo.set_label(recent[0]["clip_id"], "wake_word", label_source="manual")
    return jsonify({"labelled_clip": recent[0]["clip_id"]})


@bp.get("/devices")
def devices():
    state = get_state()
    try:
        available = AudioStream.list_devices()
    except Exception as exc:
        return jsonify({"devices": [], "error": str(exc)})
    return jsonify({
        "devices": available,
        "selected": state.config["audio"].get("device"),
    })


@bp.post("/device")
def set_device():
    body = request.get_json(silent=True) or {}
    raw = body.get("index")
    index = None if raw in (None, "", "default") else int(raw)

    state = get_state()
    state.update_config({"audio": {"device": index}})
    if state.has_detector:
        state.detector.set_device(index)
    return jsonify({"selected": index})


@bp.get("/spectrogram")
def spectrogram():
    state = get_state()
    if not state.has_detector:
        return jsonify({"mel": []})
    frames = int(request.args.get("frames", 64))
    return jsonify({"mel": state.detector.get_spectrogram(max_frames=frames)})


@bp.post("/reset-stats")
def reset_stats():
    state = get_state()
    state.detector.events.reset_stats()
    return jsonify(state.detector.events.stats)
