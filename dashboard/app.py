"""Web server.

Serves the built React app and mounts the API blueprints. Live telemetry goes
out over SocketIO, but only while a browser is actually connected -- the old
version pushed a full status payload plus a freshly computed spectrogram ten
times a second whether anyone was watching or not.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, send_from_directory
from flask_socketio import SocketIO

from dashboard.api import all_blueprints
from dashboard.state import AppState, init_state
from utils.logger import get_logger

logger = get_logger("dashboard")

STATIC_DIR = Path(__file__).parent / "static"
DIST_DIR = STATIC_DIR / "dist"


def create_app(config_path: str = "config.yaml", model_path: Optional[str] = None):
    state = init_state(config_path, model_path)

    app = Flask(__name__, static_folder=None)
    app.config["SECRET_KEY"] = "pepper-wake-word"
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024

    socketio = SocketIO(
        app,
        cors_allowed_origins="*",
        async_mode="threading",
        max_http_buffer_size=64 * 1024 * 1024,
    )
    state.socketio = socketio

    for blueprint in all_blueprints():
        app.register_blueprint(blueprint)

    _register_frontend(app)
    _register_sockets(socketio, state)
    _bridge_jobs(socketio, state)

    return app, socketio, state


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------


def _register_frontend(app: Flask) -> None:
    @app.get("/api/health")
    def health():
        return jsonify({"ok": True, "ui_built": (DIST_DIR / "index.html").exists()})

    @app.get("/")
    def index():
        return _serve_index()

    @app.get("/<path:requested>")
    def assets(requested: str):
        # An unmatched /api/ path is a genuine 404, not a client-side route.
        # Serving index.html here would make every API probe look like a
        # success -- the collector-mode check in the UI depends on this.
        if requested.startswith("api/"):
            return jsonify({"error": f"no such endpoint: /{requested}"}), 404

        candidate = DIST_DIR / requested
        if candidate.is_file():
            return send_from_directory(str(DIST_DIR), requested)
        # Unknown non-API path: let the client-side router handle it.
        return _serve_index()

    def _serve_index():
        if (DIST_DIR / "index.html").exists():
            return send_from_directory(str(DIST_DIR), "index.html")
        return (
            "<!doctype html><meta charset='utf-8'>"
            "<title>Pepper — UI not built</title>"
            "<style>body{font-family:system-ui;max-width:38rem;margin:12vh auto;"
            "padding:0 1.5rem;line-height:1.6;color:#e7e7ea;background:#101014}"
            "code{background:#1e1e26;padding:.15em .4em;border-radius:4px}</style>"
            "<h1>The interface has not been built yet</h1>"
            "<p>Build it once, then reload this page:</p>"
            "<pre><code>cd ui\nnpm install\nnpm run build</code></pre>"
            "<p>The API is already running — try "
            "<a href='/api/health' style='color:#7dd3fc'>/api/health</a>.</p>",
            200,
        )


# ---------------------------------------------------------------------------
# Live telemetry
# ---------------------------------------------------------------------------


class TelemetryPusher:
    """Pushes detector state to connected clients, and only while connected."""

    def __init__(self, socketio: SocketIO, state: AppState):
        self.socketio = socketio
        self.state = state
        self.clients = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def client_connected(self) -> None:
        with self._lock:
            self.clients += 1
            if self.state.has_detector:
                self.state.detector.add_listener()
            if self._thread is None or not self._thread.is_alive():
                self._stop.clear()
                self._thread = threading.Thread(
                    target=self._loop, name="telemetry", daemon=True
                )
                self._thread.start()

    def client_disconnected(self) -> None:
        with self._lock:
            self.clients = max(0, self.clients - 1)
            if self.state.has_detector:
                self.state.detector.remove_listener()
            if self.clients == 0:
                self._stop.set()

    def _loop(self) -> None:
        interval = self.state.config["server"]["update_interval_ms"] / 1000.0
        spectrogram_every = max(1, int(0.1 / interval)) if interval < 0.1 else 1
        tick = 0

        while not self._stop.wait(interval):
            if self.clients == 0:
                break
            if not self.state.has_detector:
                continue

            detector = self.state.detector
            payload = detector.get_status()

            if payload["is_running"]:
                tick += 1
                if tick % spectrogram_every == 0:
                    # Reuses the mel already computed for inference.
                    payload["mel"] = detector.get_spectrogram(max_frames=48)
            else:
                # An idle tick still sends the *whole* status shape. Emitting a
                # partial payload here meant every consumer had to guard every
                # field, and one that did not -- the session counters on the
                # Live page -- threw on the first tick after Stop and took the
                # entire interface down with it.
                idle_interval = max(interval, 1.0)
                self._stop.wait(idle_interval - interval)

            self.socketio.emit("frame", payload)


def _register_sockets(socketio: SocketIO, state: AppState) -> None:
    pusher = TelemetryPusher(socketio, state)
    state.telemetry = pusher

    @socketio.on("connect")
    def on_connect():
        pusher.client_connected()
        logger.debug("Client connected (%d total)", pusher.clients)

    @socketio.on("disconnect")
    def on_disconnect():
        pusher.client_disconnected()
        logger.debug("Client disconnected (%d left)", pusher.clients)


def _bridge_jobs(socketio: SocketIO, state: AppState) -> None:
    """Forward job progress to the browser so training charts update live."""

    def listener(payload: dict) -> None:
        try:
            socketio.emit("job", payload)
        except Exception:
            logger.debug("Job emit failed", exc_info=True)

    state.runner.add_listener(listener)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_dashboard(config_path: str = "config.yaml", model_path: Optional[str] = None,
                  autostart: bool = False, open_browser: bool = False) -> None:
    """Serve the interface.

    The detector does **not** start on its own. Opening a window should not
    switch on your microphone, and starting a training run or a recording
    session while something already holds the microphone fails in confusing
    ways. Press Start on the Listen page, or pass ``--listen``.
    """
    app, socketio, state = create_app(config_path, model_path)

    server = state.config["server"]
    use_https = bool(server.get("https", False))
    port = int(server.get("https_port", 8443) if use_https else server.get("port", 8765))
    host = server.get("host", "0.0.0.0")

    ssl_context = None
    if use_https:
        from sharing.netinfo import ensure_certificate

        ssl_context = ensure_certificate(server.get("cert_dir", "certs"))

    if autostart:
        try:
            state.detector.start()
        except FileNotFoundError as exc:
            logger.warning("Detector not started: %s", exc)
        except Exception:
            logger.exception("Detector failed to start")

    _print_banner(port, use_https, listening=autostart)

    if open_browser:
        import webbrowser

        scheme = "https" if use_https else "http"
        threading.Timer(1.2, lambda: webbrowser.open(f"{scheme}://localhost:{port}")).start()

    try:
        socketio.run(
            app, host=host, port=port, debug=False,
            allow_unsafe_werkzeug=True,
            **({"ssl_context": ssl_context} if ssl_context else {}),
        )
    except KeyboardInterrupt:
        pass
    finally:
        state.shutdown()


def _print_banner(port: int, https: bool, listening: bool = False) -> None:
    from sharing.netinfo import server_urls

    urls = server_urls(port, https)
    logger.info("")
    logger.info("  Pepper is running")
    logger.info("    on this computer : %s", urls["local"])
    logger.info("    on your phone    : %s", urls["lan"])
    logger.info("")
    if listening:
        logger.info("  The microphone is on (--listen).")
    else:
        logger.info("  The microphone is off. Press Start on the Listen page to")
        logger.info("  begin detecting, or start a recording session first.")
    if urls["microphone_warning"]:
        logger.info("")
        logger.info("  Note: %s", urls["microphone_warning"])
    logger.info("")
