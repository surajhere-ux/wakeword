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
from data_store import CANDIDATE_TYPES, LABELS, TAGS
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
        "label_help": {
            "wake_word": "Someone says the wake word. Trains as a positive.",
            "hard_negative": "Speech or a sound that is NOT the wake word.",
            "background": "Music, TV, or room tone. Also used as noise for augmentation.",
            "ignore": "Unusable — clipped, empty, or the wrong wake word.",
            "unreviewed": "Not judged yet.",
        },
    })


@bp.get("/clips")
def clips():
    state = get_state()
    result = state.repo.query(
        labels=_csv("labels"),
        contributors=_csv("contributors"),
        sources=_csv("sources"),
        candidate_types=_csv("candidate_types"),
        tags=_csv("tags"),
        source_pack=request.args.get("pack"),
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


@bp.post("/maintenance/prune")
def prune():
    removed = get_state().repo.prune_missing()
    return jsonify({"removed": removed})
