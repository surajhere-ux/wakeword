"""Recording sessions.

A session is one sitting at the microphone: a run through the guided prompts,
or an open-mic stretch where everything is kept and judged afterwards. Grouping
clips this way is what makes "record now, review later" practical -- five
minutes of open mic is sixty clips, and nobody wants to meet those sixty clips
one at a time with no idea which were which.

It also makes the highest-value recording for this project a two-step job:
leave the mic open with music playing, then label the whole session
``background`` in one action.
"""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from dashboard.state import get_state
from data_store import LABELS, SESSION_KINDS
from utils.logger import get_logger

logger = get_logger("api.sessions")

bp = Blueprint("sessions", __name__, url_prefix="/api/sessions")


@bp.get("")
def list_sessions():
    raw = request.args.get("kinds")
    return jsonify({
        "sessions": get_state().repo.list_sessions(
            kinds=[k for k in raw.split(",") if k] if raw else None,
            limit=min(int(request.args.get("limit", 100)), 500),
        ),
        "kinds": list(SESSION_KINDS),
    })


@bp.post("")
def start_session():
    body = request.get_json(silent=True) or {}
    kind = body.get("kind", "guided")
    if kind not in SESSION_KINDS:
        return jsonify({"error": f"kind must be one of {list(SESSION_KINDS)}"}), 400

    state = get_state()
    session = state.repo.start_session(
        session_id=body.get("session_id"),
        name=(body.get("name") or "").strip()[:80],
        kind=kind,
        contributor=(body.get("contributor") or "me").strip()[:40] or "me",
        template_id=body.get("template_id"),
        notes=(body.get("notes") or "")[:500],
    )
    logger.info("Session %s started (%s)", session["session_id"], kind)
    return jsonify(session)


@bp.get("/<session_id>")
def get_session(session_id: str):
    session = get_state().repo.get_session(session_id)
    return (jsonify(session), 200) if session else (jsonify({"error": "not found"}), 404)


@bp.patch("/<session_id>")
def update_session(session_id: str):
    body = request.get_json(silent=True) or {}
    session = get_state().repo.update_session(
        session_id,
        name=(body["name"].strip()[:80] if "name" in body else None),
        notes=(body["notes"][:500] if "notes" in body else None),
    )
    return (jsonify(session), 200) if session else (jsonify({"error": "not found"}), 404)


@bp.post("/<session_id>/end")
def end_session(session_id: str):
    session = get_state().repo.end_session(session_id)
    return (jsonify(session), 200) if session else (jsonify({"error": "not found"}), 404)


@bp.post("/<session_id>/label-all")
def label_all(session_id: str):
    """Label every clip in a session at once.

    ``only_unreviewed`` defaults to true so this never quietly overwrites
    judgements already made by hand.
    """
    body = request.get_json(silent=True) or {}
    label = body.get("label")
    if label not in LABELS:
        return jsonify({"error": f"label must be one of {list(LABELS)}"}), 400

    state = get_state()
    labels = ["unreviewed"] if body.get("only_unreviewed", True) else None
    clips = state.repo.query(sessions=[session_id], labels=labels, limit=1_000_000)["items"]
    if not clips:
        return jsonify({"updated": 0, "note": "nothing to label in this session"})

    result = state.repo.bulk_set_label(
        [c["clip_id"] for c in clips], label, body.get("tags"), label_source="session"
    )
    result["session"] = state.repo.get_session(session_id)
    return jsonify(result)


@bp.delete("/<session_id>")
def delete_session(session_id: str):
    delete_clips = request.args.get("delete_clips") == "true"
    return jsonify(get_state().repo.delete_session(session_id, delete_clips=delete_clips))
