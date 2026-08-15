"""Sharing: export packs, import packs, LAN access, collector builds."""

from __future__ import annotations

import time
from pathlib import Path

from flask import Blueprint, jsonify, request, send_file
from werkzeug.utils import secure_filename

from dashboard.state import get_state
from sharing import PACK_SUFFIX, PackError, export_pack, import_pack, inspect_pack
from sharing.netinfo import qr_data_uri, server_urls
from utils.logger import get_logger

logger = get_logger("api.share")

bp = Blueprint("share", __name__, url_prefix="/api/share")

MAX_PACK_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB


def _pack_dir(state) -> Path:
    directory = Path(state.config.get("sharing", {}).get("pack_dir", "data/packs"))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _register_handlers(state) -> None:
    runner = state.runner
    if getattr(runner, "_share_handlers_registered", False):
        return

    def do_export(ctx):
        params = ctx._job.params
        name = params.get("name") or (
            f"{state.wake_word}_{params.get('contributor', 'me')}_"
            f"{time.strftime('%Y-%m-%d')}"
        )
        output = _pack_dir(state) / f"{secure_filename(name)}{PACK_SUFFIX}"
        return export_pack(
            state.repo, output,
            contributor=params.get("contributor", "me"),
            wake_word=state.wake_word,
            labels=params.get("labels"),
            contributors=params.get("contributors"),
            include_unreviewed=params.get("include_unreviewed", False),
            note=params.get("note", ""),
            ctx=ctx,
        )

    def do_import(ctx):
        params = ctx._job.params
        return import_pack(
            state.repo, params["path"],
            dest_dir=state.config.get("sharing", {}).get("import_dir", "data/imported"),
            contributor_override=params.get("contributor"),
            allow_wake_word_mismatch=params.get("allow_mismatch", False),
            review_all=params.get("review_all", True),
            ctx=ctx,
        )

    def do_build_collector(ctx):
        from sharing.build_exe import build_collector

        return build_collector(ctx=ctx, wake_word=state.wake_word)

    runner.register("export_pack", do_export)
    runner.register("import_pack", do_import)
    runner.register("build_collector", do_build_collector)
    runner._share_handlers_registered = True


@bp.get("/network")
def network():
    """How to reach this server from a phone, and whether the mic will work."""
    state = get_state()
    server = state.config.get("server", {})
    https = bool(server.get("https", False))
    port = int(server.get("https_port", 8443) if https else server.get("port", 8765))

    urls = server_urls(port, https)
    urls["qr"] = qr_data_uri(urls["lan"])
    urls["https_enabled"] = https
    return jsonify(urls)


@bp.post("/https")
def toggle_https():
    """Turn on TLS so phone browsers will grant microphone access."""
    body = request.get_json(silent=True) or {}
    enabled = bool(body.get("enabled", True))

    state = get_state()
    state.update_config({"server": {"https": enabled}})

    generated = None
    if enabled:
        from sharing.netinfo import ensure_certificate

        cert, _ = ensure_certificate(state.config["server"].get("cert_dir", "certs"))
        generated = cert

    return jsonify({
        "https": enabled,
        "certificate": generated,
        "restart_required": True,
        "message": (
            "Restart the server to switch to HTTPS. Your phone will warn that "
            "the certificate is not trusted — choose Advanced, then Proceed."
            if enabled else "Restart the server to switch back to HTTP."
        ),
    })


# -- packs -----------------------------------------------------------------


@bp.get("/packs")
def packs():
    state = get_state()
    directory = _pack_dir(state)
    files = []
    for path in sorted(directory.glob(f"*{PACK_SUFFIX}"), reverse=True):
        entry = {
            "name": path.name,
            "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
            "modified": path.stat().st_mtime,
        }
        try:
            manifest = inspect_pack(path)
            entry.update(
                contributor=manifest.get("contributor"),
                clip_count=manifest.get("clip_count"),
                wake_word=manifest.get("wake_word"),
                label_counts=manifest.get("label_counts"),
            )
        except PackError as exc:
            entry["error"] = str(exc)
        files.append(entry)

    return jsonify({"packs": files, "imported": state.repo.list_packs()})


@bp.post("/export")
def start_export():
    state = get_state()
    _register_handlers(state)
    params = request.get_json(silent=True) or {}
    job = state.runner.submit("export_pack", "Export data pack", params, exclusive=False)
    return jsonify(job.to_dict())


@bp.get("/packs/<path:name>/download")
def download_pack(name: str):
    state = get_state()
    path = _pack_dir(state) / secure_filename(name)
    if not path.exists():
        return jsonify({"error": "not found"}), 404
    # Absolute, because send_file resolves relative paths against dashboard/.
    return send_file(str(path.resolve()), as_attachment=True, download_name=path.name)


@bp.delete("/packs/<path:name>")
def delete_pack(name: str):
    state = get_state()
    path = _pack_dir(state) / secure_filename(name)
    if not path.exists():
        return jsonify({"error": "not found"}), 404
    path.unlink()
    return jsonify({"deleted": True})


@bp.post("/inspect")
def inspect():
    """Show what a pack contains before committing to importing it."""
    upload = request.files.get("pack")
    if upload is None:
        return jsonify({"error": "no pack file in request"}), 400

    state = get_state()
    staging = _pack_dir(state) / "_incoming"
    staging.mkdir(parents=True, exist_ok=True)
    path = staging / secure_filename(upload.filename or f"incoming{PACK_SUFFIX}")
    upload.save(str(path))

    try:
        manifest = inspect_pack(path)
    except PackError as exc:
        path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400

    manifest["staged_path"] = str(path)
    manifest["wake_word_matches"] = (
        (manifest.get("wake_word") or "").lower() == state.wake_word.lower()
    )
    manifest.pop("clips", None)
    return jsonify(manifest)


@bp.post("/import")
def start_import():
    state = get_state()
    _register_handlers(state)

    body = request.get_json(silent=True) or {}
    path = body.get("path")
    if not path or not Path(path).exists():
        return jsonify({"error": "path is required and must exist"}), 400

    job = state.runner.submit(
        "import_pack", f"Import {Path(path).name}", body, exclusive=False
    )
    return jsonify(job.to_dict())


# -- collector -------------------------------------------------------------


@bp.get("/collector")
def collector_status():
    from sharing.build_exe import collector_status as status

    return jsonify(status())


@bp.post("/collector/build")
def build_collector():
    state = get_state()
    _register_handlers(state)
    job = state.runner.submit(
        "build_collector", "Build collector app",
        request.get_json(silent=True) or {},
    )
    return jsonify(job.to_dict())


@bp.get("/collector/download")
def download_collector():
    from sharing.build_exe import DIST_DIR

    candidates = sorted(Path(DIST_DIR).glob("*.exe")) + sorted(Path(DIST_DIR).glob("*.zip"))
    if not candidates:
        return jsonify({"error": "nothing built yet"}), 404
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    return send_file(str(newest), as_attachment=True, download_name=newest.name)


@bp.get("/contributors")
def contributors():
    return jsonify({"contributors": get_state().repo.contributors()})
