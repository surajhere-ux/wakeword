"""Clip browsing, review, and labelling.

One screen covers every clip in the system -- old live captures, new guided
recordings, and imported contributor packs.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from flask import Blueprint, jsonify, request, send_file

from dashboard.state import get_state
from data_store import CANDIDATE_TYPES, LABEL_HELP, LABELS, TAGS
from utils.logger import get_logger

logger = get_logger("api.data")

bp = Blueprint("data", __name__, url_prefix="/api/data")


def _csv(name: str):
    raw = request.args.get(name)
    return [v for v in raw.split(",") if v] if raw else None


@bp.get("/vocabulary")
def vocabulary():
    """Label/tag vocabulary, so the UI never hardcodes it."""
    return jsonify({
        "labels": list(LABELS),
        "tags": list(TAGS),
        "candidate_types": list(CANDIDATE_TYPES),
        "label_help": LABEL_HELP,
    })


@bp.get("/clips")
def clips():
    state = get_state()
    result = state.repo.query(
        labels=_csv("labels"),
        contributors=_csv("contributors"),
        sources=_csv("sources"),
        candidate_types=_csv("candidate_types"),
        sessions=_csv("sessions"),
        tags=_csv("tags"),
        source_pack=request.args.get("pack"),
        window_sources=_csv("window_sources"),
        min_score=request.args.get("min_score", type=float),
        max_score=request.args.get("max_score", type=float),
        search=request.args.get("search"),
        order_by=request.args.get("order_by", "recorded_at"),
        descending=request.args.get("order", "desc") == "desc",
        limit=min(int(request.args.get("limit", 60)), 500),
        offset=int(request.args.get("offset", 0)),
    )
    return jsonify(result)


@bp.get("/clips/<clip_id>")
def clip(clip_id: str):
    item = get_state().repo.get_clip(clip_id)
    return (jsonify(item), 200) if item else (jsonify({"error": "not found"}), 404)


@bp.post("/clips/<clip_id>/label")
def label_clip(clip_id: str):
    body = request.get_json(silent=True) or {}
    label = body.get("label")
    if label not in LABELS:
        return jsonify({"error": f"label must be one of {list(LABELS)}"}), 400

    ok = get_state().repo.set_label(
        clip_id, label, body.get("tags"), notes=body.get("notes")
    )
    return (jsonify({"ok": True}), 200) if ok else (jsonify({"error": "not found"}), 404)


@bp.post("/clips/<clip_id>/window")
def set_window(clip_id: str):
    """Move the 1.5 s the model is trained on within this clip.

    Only positives need this: a wake word that arrives late in the recording
    would otherwise be cropped out, and the clip would train as a positive
    containing no wake word.
    """
    body = request.get_json(silent=True) or {}
    try:
        offset = float(body.get("offset_s"))
    except (TypeError, ValueError):
        return jsonify({"error": "offset_s must be a number"}), 400
    if offset < 0:
        return jsonify({"error": "offset_s must not be negative"}), 400

    ok = get_state().repo.set_window(clip_id, offset, score=None, source="manual")
    return (jsonify({"ok": True, "offset_s": offset}), 200) if ok else (
        jsonify({"error": "not found"}), 404
    )


@bp.post("/clips/bulk-label")
def bulk_label():
    body = request.get_json(silent=True) or {}
    label = body.get("label")
    clip_ids = body.get("clip_ids") or []
    if label not in LABELS:
        return jsonify({"error": f"label must be one of {list(LABELS)}"}), 400
    if not clip_ids:
        return jsonify({"error": "clip_ids is required"}), 400

    return jsonify(get_state().repo.bulk_set_label(clip_ids, label, body.get("tags")))


@bp.post("/undo")
def undo():
    return jsonify(get_state().repo.undo_last())


@bp.delete("/clips/<clip_id>")
def delete_clip(clip_id: str):
    ok = get_state().repo.delete_clip(clip_id)
    return (jsonify({"ok": True}), 200) if ok else (jsonify({"error": "not found"}), 404)


@bp.get("/stats")
def stats():
    state = get_state()
    data = state.repo.stats()
    data["contributors_detail"] = state.repo.contributors()
    data["packs"] = state.repo.list_packs()
    return jsonify(data)


@bp.get("/audio/<clip_id>")
def audio(clip_id: str):
    """Stream a clip's WAV. Paths come from the DB, never from the URL."""
    state = get_state()
    item = state.repo.get_clip(clip_id)
    if item is None:
        return jsonify({"error": "not found"}), 404

    path = state.repo.resolve_path(item["audio_path"])
    if not path.exists():
        return jsonify({"error": "audio file missing"}), 404

    return send_file(str(path), mimetype="audio/wav", conditional=True)


@bp.get("/waveform/<clip_id>")
def waveform(clip_id: str):
    """Downsampled peak envelope, so the browser does not decode whole files."""
    import soundfile as sf

    state = get_state()
    item = state.repo.get_clip(clip_id)
    if item is None:
        return jsonify({"error": "not found"}), 404

    path = state.repo.resolve_path(item["audio_path"])
    if not path.exists():
        return jsonify({"error": "audio file missing"}), 404

    buckets = min(int(request.args.get("buckets", 240)), 1000)
    audio_data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)

    if len(audio_data) < buckets:
        peaks = np.abs(audio_data)
    else:
        trimmed = audio_data[: len(audio_data) // buckets * buckets]
        peaks = np.abs(trimmed.reshape(buckets, -1)).max(axis=1)

    peak = float(peaks.max()) or 1.0
    return jsonify({
        "peaks": np.round(peaks / peak, 3).tolist(),
        "duration_s": round(len(audio_data) / sr, 3),
        "sample_rate": sr,
    })


@bp.post("/maintenance/backfill")
def backfill():
    """Compute hashes/durations for clips missing them (needed for dedupe)."""
    state = get_state()

    def handler(ctx):
        ctx.log("Scanning clips for missing metadata")
        result = state.repo.backfill_metadata(
            progress=lambda done, total: ctx.progress(
                done / max(total, 1), "hashing", f"{done}/{total} clips"
            )
        )
        ctx.log(f"Updated {result['updated']} clips, {result['duplicates']} duplicates")
        return result

    state.runner.register("backfill", handler)
    job = state.runner.submit("backfill", "Backfill clip metadata", exclusive=False)
    return jsonify(job.to_dict())


@bp.post("/maintenance/relocate")
def relocate():
    """Find the wake word inside every positive again, using the current model.

    Offsets are cached, so a clip located by a weak early model keeps that
    position forever unless asked to reconsider. After training a better model
    this is worth re-running -- especially for the clips it could not find at
    all last time.
    """
    state = get_state()
    body = request.get_json(silent=True) or {}
    only_guessed = bool(body.get("only_guessed", True))

    def handler(ctx):
        from data_generator.windowing import WakeWordLocator
        from utils.audio_utils import frontend_from_config, load_frontend_spec

        model_path = state.models_dir / "wake_word.onnx"
        spec = (
            load_frontend_spec(model_path.with_suffix(".frontend.json"))
            or frontend_from_config(state.config)
        )
        locator = WakeWordLocator(model_path, spec, state.config["audio"]["sample_rate"])
        if not locator.available:
            raise RuntimeError(
                f"No usable model to locate with: {locator.unavailable_reason}. "
                f"Train one first."
            )

        # Default to only the ones the model previously could not find.
        # Re-locating everything is available but rarely what you want: a
        # position set by hand is a human decision and gets overwritten too.
        clips = state.repo.query(
            labels=["wake_word"],
            window_sources=["energy"] if only_guessed else None,
            limit=1_000_000,
        )["items"]

        ctx.log(f"Re-locating the wake word in {len(clips)} recordings")
        result = locator.locate_clips(state.repo, clips, ctx)
        ctx.log(
            f"Found by model: {result['model']}, still guessing: {result['energy']}"
        )
        return result

    state.runner.register("relocate", handler)
    job = state.runner.submit("relocate", "Re-locate wake words", exclusive=False)
    return jsonify(job.to_dict())


@bp.post("/maintenance/prune")
def prune():
    removed = get_state().repo.prune_missing()
    return jsonify({"removed": removed})
