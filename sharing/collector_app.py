"""The standalone collector your friends run.

Deliberately minimal: no PyTorch, no ONNX, no model, no training. It records
guided prompts, lets the recorder review their own clips, and exports a
``.pepperpack`` to send back. That keeps the packaged executable small and
means a contributor needs no GPU and no setup.

It serves the same React bundle as the main app, with ``/api/collector/info``
telling the UI to run in collector mode.
"""

from __future__ import annotations

# Before NumPy loads: small-matrix work is faster on a single BLAS thread.
from utils.runtime import configure_threads

configure_threads(1)

import argparse  # noqa: E402
import io
import json
import sys
import time
import uuid
import webbrowser
from pathlib import Path

import numpy as np
import soundfile as sf
from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

TARGET_SR = 16000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def _base_dir() -> Path:
    """Where bundled assets live -- PyInstaller unpacks to a temp folder."""
    if getattr(sys, "_MEIPASS", None):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def _work_dir() -> Path:
    """Where recordings are written -- next to the executable, not in temp."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / "pepper-recordings"
    return Path.cwd() / "data" / "collector"


def create_collector_app(wake_word: str = "pepper", contributor: str = "") -> Flask:
    from data_store import ClipRepository
    from sharing.packager import PACK_SUFFIX, export_pack

    work = _work_dir()
    clips_dir = work / "clips"
    packs_dir = work / "packs"
    for directory in (clips_dir, packs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    repo = ClipRepository(work / "collector.db", wake_word=wake_word)
    repo.project_root = work

    dist = _base_dir() / "dashboard" / "static" / "dist"

    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    # -- identity ---------------------------------------------------------

    @app.get("/api/collector/info")
    def info():
        return jsonify({
            "mode": "collector",
            "wake_word": wake_word,
            "contributor": contributor,
            "work_dir": str(work),
            "stats": repo.stats(),
        })

    @app.post("/api/collector/contributor")
    def set_contributor():
        nonlocal contributor
        body = request.get_json(silent=True) or {}
        contributor = (body.get("name") or "").strip()[:40] or "friend"
        (work / "contributor.txt").write_text(contributor, encoding="utf-8")
        return jsonify({"contributor": contributor})

    # -- recording --------------------------------------------------------

    @app.get("/api/record/templates")
    def templates():
        from data_store import build_templates

        return jsonify({
            "wake_word": wake_word,
            "templates": build_templates(wake_word),
            "contributor": contributor,
        })

    @app.post("/api/record/session")
    def session():
        body = request.get_json(silent=True) or {}
        return jsonify(repo.start_session(
            session_id=body.get("session_id"),
            name=(body.get("name") or "").strip()[:80],
            kind=body.get("kind", "guided"),
            contributor=contributor or "friend",
            template_id=body.get("template_id"),
        ))

    # -- sessions ---------------------------------------------------------
    # The collector gets the same session handling as the studio, so an
    # open-mic stretch can be recorded now and judged afterwards rather than
    # forcing every clip to be decided the instant it is recorded.

    @app.get("/api/sessions")
    def list_sessions():
        from data_store import SESSION_KINDS

        return jsonify({
            "sessions": repo.list_sessions(limit=200),
            "kinds": list(SESSION_KINDS),
        })

    @app.post("/api/sessions")
    def create_session():
        body = request.get_json(silent=True) or {}
        return jsonify(repo.start_session(
            session_id=body.get("session_id"),
            name=(body.get("name") or "").strip()[:80],
            kind=body.get("kind", "continuous"),
            contributor=contributor or "friend",
        ))

    @app.post("/api/sessions/<session_id>/end")
    def end_session(session_id: str):
        return jsonify(repo.end_session(session_id) or {"error": "not found"})

    @app.patch("/api/sessions/<session_id>")
    def rename_session(session_id: str):
        body = request.get_json(silent=True) or {}
        return jsonify(repo.update_session(
            session_id,
            name=(body["name"].strip()[:80] if "name" in body else None),
            notes=(body["notes"][:500] if "notes" in body else None),
        ) or {"error": "not found"})

    @app.post("/api/sessions/<session_id>/label-all")
    def label_session(session_id: str):
        from data_store import LABELS

        body = request.get_json(silent=True) or {}
        label = body.get("label")
        if label not in LABELS:
            return jsonify({"error": f"label must be one of {list(LABELS)}"}), 400

        labels = ["unreviewed"] if body.get("only_unreviewed", True) else None
        clips = repo.query(sessions=[session_id], labels=labels, limit=1_000_000)["items"]
        if not clips:
            return jsonify({"updated": 0})
        result = repo.bulk_set_label(
            [c["clip_id"] for c in clips], label, body.get("tags"), label_source="session"
        )
        result["session"] = repo.get_session(session_id)
        return jsonify(result)

    @app.delete("/api/sessions/<session_id>")
    def delete_session(session_id: str):
        return jsonify(repo.delete_session(
            session_id, delete_clips=request.args.get("delete_clips") == "true"
        ))

    @app.post("/api/record/upload")
    def upload():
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
            duration = len(audio) / sr
            target_n = int(round(duration * TARGET_SR))
            audio = np.interp(
                np.linspace(0, duration, target_n, endpoint=False),
                np.linspace(0, duration, len(audio), endpoint=False),
                audio,
            ).astype(np.float32)
            sr = TARGET_SR

        if len(audio) < sr * 0.2:
            return jsonify({"error": "recording too short"}), 400

        clip_id = str(uuid.uuid4())
        path = clips_dir / f"{clip_id}.wav"
        sf.write(str(path), audio, sr, subtype="PCM_16")

        form = request.form
        candidate_type = form.get("candidate_type", "prompted")
        stored = repo.add_clip(
            audio_path=path, audio=audio, clip_id=clip_id,
            source="guided_recording",
            contributor=contributor or "friend",
            candidate_type=candidate_type if candidate_type in ("prompted", "continuous")
            else "prompted",
            label=form.get("label", "unreviewed"),
            tags=[t for t in (form.get("tags") or "").split(",") if t],
            prompt=form.get("prompt"),
            session_id=form.get("session_id", ""),
            speaker_id=contributor or "friend",
            device_id=form.get("device_id", "browser"),
            sample_rate=sr,
            label_source="prompt",
        )
        if stored is None:
            path.unlink(missing_ok=True)
            return jsonify({"duplicate": True})

        return jsonify({"clip_id": clip_id, "duration_s": round(len(audio) / sr, 2)})

    # -- review -----------------------------------------------------------

    @app.get("/api/data/vocabulary")
    def vocabulary():
        from data_store import CANDIDATE_TYPES, LABEL_HELP, LABELS, TAGS

        return jsonify({
            "labels": list(LABELS),
            "tags": list(TAGS),
            "candidate_types": list(CANDIDATE_TYPES),
            "label_help": LABEL_HELP,
        })

    @app.get("/api/data/clips")
    def clips():
        def csv(name):
            raw = request.args.get(name)
            return [v for v in raw.split(",") if v] if raw else None

        return jsonify(repo.query(
            labels=csv("labels"),
            sessions=csv("sessions"),
            candidate_types=csv("candidate_types"),
            limit=min(int(request.args.get("limit", 60)), 300),
            offset=int(request.args.get("offset", 0)),
        ))

    @app.get("/api/data/stats")
    def stats():
        return jsonify(repo.stats())

    @app.post("/api/data/clips/<clip_id>/label")
    def label(clip_id: str):
        body = request.get_json(silent=True) or {}
        ok = repo.set_label(clip_id, body.get("label"), body.get("tags"))
        return (jsonify({"ok": True}), 200) if ok else (jsonify({"error": "not found"}), 404)

    @app.post("/api/data/undo")
    def undo():
        return jsonify(repo.undo_last())

    @app.delete("/api/data/clips/<clip_id>")
    def delete(clip_id: str):
        return jsonify({"ok": repo.delete_clip(clip_id)})

    @app.get("/api/data/audio/<clip_id>")
    def audio(clip_id: str):
        item = repo.get_clip(clip_id)
        if item is None:
            return jsonify({"error": "not found"}), 404
        path = repo.resolve_path(item["audio_path"])
        if not path.exists():
            return jsonify({"error": "audio file missing"}), 404
        return send_file(str(path), mimetype="audio/wav", conditional=True)

    # -- export -----------------------------------------------------------

    @app.post("/api/collector/export")
    def export():
        name = secure_filename(
            f"{wake_word}_{contributor or 'friend'}_{time.strftime('%Y-%m-%d')}"
        )
        output = packs_dir / f"{name}{PACK_SUFFIX}"
        try:
            result = export_pack(
                repo, output,
                contributor=contributor or "friend",
                wake_word=wake_word,
                include_unreviewed=True,
                note=request.get_json(silent=True, force=True).get("note", "")
                if request.data else "",
            )
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

        result["download_url"] = f"/api/collector/download/{output.name}"
        result["folder"] = str(packs_dir)
        return jsonify(result)

    @app.get("/api/collector/download/<path:name>")
    def download(name: str):
        path = packs_dir / secure_filename(name)
        if not path.exists():
            return jsonify({"error": "not found"}), 404
        return send_file(str(path), as_attachment=True, download_name=path.name)

    # -- frontend ---------------------------------------------------------

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True, "mode": "collector"})

    @app.get("/")
    def index():
        return send_from_directory(str(dist), "index.html")

    @app.get("/<path:requested>")
    def assets(requested: str):
        if requested.startswith("api/"):
            return jsonify({"error": f"no such endpoint: /{requested}"}), 404
        candidate = dist / requested
        if candidate.is_file():
            return send_from_directory(str(dist), requested)
        return send_from_directory(str(dist), "index.html")

    return app


def _selftest() -> None:
    """Prove a built executable actually runs on this machine.

    A one-file build unpacks its libraries into a temp folder at every launch,
    and that unpacking can fail -- a half-written exe, or antivirus holding a
    DLL mid-scan, produces "decompression resulted in return code -1" and the
    program dies before any of this code runs. The build step calls this so a
    broken bundle is caught here instead of on the machine you sent it to.
    """
    # Imports only: building the app would create a database next to the
    # executable, and the recordings folder there belongs to the person using
    # it, not to a test.
    import numpy  # noqa: F401  -- the bundled native libraries
    import soundfile  # noqa: F401
    from data_store import ClipRepository  # noqa: F401
    from sharing.packager import export_pack  # noqa: F401

    dist = _base_dir() / "dashboard" / "static" / "dist"
    if not (dist / "index.html").exists():
        raise SystemExit(f"FAILED: the web interface is missing from the bundle ({dist})")

    assets = list((dist / "assets").glob("*.js")) if (dist / "assets").is_dir() else []
    if not assets:
        raise SystemExit("FAILED: the web interface has no scripts in the bundle")

    print(f"OK: interface and libraries unpacked ({len(assets)} scripts)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Pepper collector — record wake word data for a friend"
    )
    parser.add_argument("--wake-word", default=None)
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--no-https", action="store_true",
                        help="Serve plain HTTP (phone microphones will not work)")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--selftest", action="store_true",
                        help="Check the bundle unpacked correctly and exit")
    args = parser.parse_args(argv)

    if args.selftest:
        _selftest()
        return

    bundled = _base_dir() / "collector_config.json"
    settings = {}
    if bundled.exists():
        try:
            settings = json.loads(bundled.read_text(encoding="utf-8"))
        except ValueError:
            pass

    wake_word = args.wake_word or settings.get("wake_word", "pepper")

    work = _work_dir()
    work.mkdir(parents=True, exist_ok=True)
    name_file = work / "contributor.txt"
    contributor = name_file.read_text(encoding="utf-8").strip() if name_file.exists() else ""

    app = create_collector_app(wake_word, contributor)

    from sharing.netinfo import ensure_certificate, prepare_console, qr_ascii, server_urls

    # This runs on somebody else's machine, in whatever console it gives us.
    # A legacy Windows code page cannot encode the QR's block characters, and
    # printing them there is fatal -- so ask first, and draw in ASCII if not.
    unicode_ok = prepare_console()

    use_https = not args.no_https
    ssl_context = ensure_certificate(work / "certs") if use_https else None
    urls = server_urls(args.port, use_https)

    print()
    print("=" * 62)
    print(f"  Pepper Collector - recording data for the wake word '{wake_word}'")
    print("=" * 62)
    print()
    print(f"  On this computer : {urls['local']}")
    print(f"  On your phone    : {urls['lan']}")
    print()
    print("  Your phone must be on the same Wi-Fi as this computer.")
    if use_https:
        print("  The browser will warn the certificate is not trusted -")
        print("  choose Advanced, then Proceed. That is expected and safe;")
        print("  the certificate is generated on this machine and never leaves it.")
    else:
        print("  WARNING: running without HTTPS. Phone browsers will refuse")
        print("  microphone access. Restart without --no-https to record.")
    print()
    print(f"  Recordings are saved to: {work}")
    print()
    ascii_qr = qr_ascii(urls["lan"], ascii_only=not unicode_ok)
    if ascii_qr:
        print("  Scan this with your phone camera:")
        print(ascii_qr)
    print("  Nothing is recorded until you press Start in the browser.")
    print("  Press Ctrl+C here when you are finished.")
    print()

    if not args.no_browser:
        import threading

        threading.Timer(1.5, lambda: webbrowser.open(urls["local"])).start()

    try:
        app.run(host=args.host, port=args.port, debug=False, threaded=True,
                ssl_context=ssl_context)
    except KeyboardInterrupt:
        print("\nStopped. Send your .pepperpack file from:")
        print(f"  {work / 'packs'}")


if __name__ == "__main__":
    main()
