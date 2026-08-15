"""Guided recording.

The browser records raw PCM through the Web Audio API, resamples to 16 kHz
mono, encodes a WAV client-side and uploads it. Doing the encoding in the
browser avoids needing ffmpeg or an Opus decoder on the server, and means a
phone and a desktop produce byte-compatible files.

A server-microphone mode is also provided for the case where a browser refuses
microphone access (getUserMedia requires a secure context, so plain
http://192.168.x.x is blocked); the phone then acts as a remote control for the
PC's microphone.
"""

from __future__ import annotations

import io
import uuid

import numpy as np
import soundfile as sf
from flask import Blueprint, jsonify, request

from dashboard.state import get_state
from data_store import build_templates
from utils.logger import get_logger

logger = get_logger("api.record")

bp = Blueprint("record", __name__, url_prefix="/api/record")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
TARGET_SR = 16000


@bp.get("/templates")
def templates():
    state = get_state()
    return jsonify({
        "wake_word": state.wake_word,
        "templates": build_templates(state.wake_word),
        "contributor": state.config.get("sharing", {}).get("contributor_name", "me"),
    })


@bp.post("/session")
def start_session():
    """Open (or reopen) a recording session so its clips can be reviewed together."""
    body = request.get_json(silent=True) or {}
    state = get_state()
    session = state.repo.start_session(
        session_id=body.get("session_id"),
        name=(body.get("name") or "").strip()[:80],
        kind=body.get("kind", "guided"),
        contributor=(body.get("contributor") or "me").strip()[:40] or "me",
        template_id=body.get("template_id"),
    )
    return jsonify(session)


@bp.post("/upload")
def upload():
    """Store one recorded clip.

    Multipart form: ``audio`` (WAV), plus label/tags/prompt/contributor fields.
    """
    state = get_state()

    upload_file = request.files.get("audio")
    if upload_file is None:
        return jsonify({"error": "no audio file in request"}), 400

    raw = upload_file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        return jsonify({"error": "recording too large"}), 413

    try:
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception as exc:
        return jsonify({"error": f"could not decode audio: {exc}"}), 400

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        audio = _resample(audio, sr, TARGET_SR)
        sr = TARGET_SR

    if len(audio) < sr * 0.2:
        return jsonify({"error": "recording too short"}), 400

    form = request.form
    label = form.get("label", "unreviewed")
    contributor = form.get("contributor", "me") or "me"
    # Segments of an open-mic session are judged afterwards, so they are stored
    # as `continuous` rather than `prompted`: nothing about them was asked for.
    candidate_type = form.get("candidate_type", "prompted")
    if candidate_type not in ("prompted", "continuous"):
        candidate_type = "prompted"

    clip_id = str(uuid.uuid4())
    raw_dir = state.data_dir / "live" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{clip_id}.wav"
    sf.write(str(path), audio, sr, subtype="PCM_16")

    tags = [t for t in (form.get("tags") or "").split(",") if t]
    stored = state.repo.add_clip(
        audio_path=path,
        audio=audio,
        clip_id=clip_id,
        source="guided_recording",
        contributor=contributor,
        candidate_type=candidate_type,
        label=label,
        tags=tags,
        prompt=form.get("prompt"),
        session_id=form.get("session_id", ""),
        speaker_id=contributor,
        device_id=form.get("device_id", "browser"),
        sample_rate=sr,
        label_source="prompt" if label != "unreviewed" else None,
        notes=form.get("notes", ""),
    )

    if stored is None:
        path.unlink(missing_ok=True)
        return jsonify({"duplicate": True, "clip_id": None}), 200

    return jsonify({
        "clip_id": clip_id,
        "duration_s": round(len(audio) / sr, 2),
        "label": label,
        "tags": tags,
    })


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear resample. Browsers already deliver 16 kHz; this is a safety net."""
    if sr_in == sr_out:
        return audio
    duration = len(audio) / sr_in
    target_n = int(round(duration * sr_out))
    src = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    dst = np.linspace(0.0, duration, num=target_n, endpoint=False)
    return np.interp(dst, src, audio).astype(np.float32)


# ---------------------------------------------------------------------------
# Server-microphone fallback
# ---------------------------------------------------------------------------

_server_rec: dict = {"thread": None, "stop": None, "result": None, "active": False}


@bp.post("/server-mic")
def server_mic():
    """Record from the machine's own microphone, driven from any device.

    Used when the browser will not grant microphone access (getUserMedia needs
    HTTPS on a LAN address).
    """
    body = request.get_json(silent=True) or {}
    seconds = float(body.get("seconds", 3.0))
    if not 0.3 <= seconds <= 120.0:
        return jsonify({"error": "seconds must be between 0.3 and 120"}), 400

    state = get_state()
    if _server_rec["active"]:
        return jsonify({"error": "a server recording is already running"}), 409
    if state.has_detector and state.detector._running:
        return jsonify({
            "error": "stop the detector first — it is holding the microphone"
        }), 409

    import sounddevice as sd

    _server_rec["active"] = True
    try:
        frames = int(seconds * TARGET_SR)
        audio = sd.rec(frames, samplerate=TARGET_SR, channels=1, dtype="float32",
                       device=state.config["audio"].get("device"))
        sd.wait()
        audio = audio[:, 0]
    except Exception as exc:
        return jsonify({"error": f"recording failed: {exc}"}), 500
    finally:
        _server_rec["active"] = False

    clip_id = str(uuid.uuid4())
    raw_dir = state.data_dir / "live" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{clip_id}.wav"
    sf.write(str(path), audio, TARGET_SR, subtype="PCM_16")

    stored = state.repo.add_clip(
        audio_path=path, audio=audio, clip_id=clip_id,
        source="guided_recording",
        contributor=body.get("contributor", "me"),
        candidate_type="prompted",
        label=body.get("label", "unreviewed"),
        tags=body.get("tags") or [],
        prompt=body.get("prompt"),
        session_id=body.get("session_id", ""),
        sample_rate=TARGET_SR,
        label_source="prompt" if body.get("label") else None,
        device_id="server_mic",
    )
    if stored is None:
        path.unlink(missing_ok=True)
        return jsonify({"duplicate": True})

    return jsonify({"clip_id": clip_id, "duration_s": round(len(audio) / TARGET_SR, 2)})


@bp.post("/collection-mode")
def collection_mode():
    """Tag the detector's auto-captures with the current prompt."""
    state = get_state()
    body = request.get_json(silent=True) or {}
    state.detector.collection_state = {
        "active": bool(body.get("active", False)),
        "session_id": body.get("session_id", ""),
        "prompt": body.get("prompt", ""),
        "label": body.get("label", ""),
    }
    return jsonify(state.detector.collection_state)
