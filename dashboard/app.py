"""
Live monitoring dashboard — Flask + SocketIO server.
Pushes real-time confidence scores, spectrograms, and detection events
to the browser via WebSocket.
"""

import time
import threading
import json
import numpy as np
from pathlib import Path

from flask import Flask, render_template, send_from_directory, request, jsonify
from flask_socketio import SocketIO

from engine.detector import WakeWordDetector
from utils.audio_utils import load_config
from utils.logger import get_logger

logger = get_logger("dashboard")


def create_app(config_path: str = "config.yaml", model_path: str = None) -> tuple:
    """Create the Flask app, SocketIO instance, and detector."""
    config = load_config(config_path)
    
    static_dir = Path(__file__).parent / "static"
    
    app = Flask(
        __name__,
        static_folder=str(static_dir),
        template_folder=str(static_dir),
    )
    app.config["SECRET_KEY"] = "wake-word-detector-2026"
    
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
    
    detector = WakeWordDetector(config_path=config_path, model_path=model_path)
    
    # ---- Routes ----
    
    @app.route("/")
    def index():
        return send_from_directory(str(static_dir), "index.html")
    
    @app.route("/api/status")
    def api_status():
        return jsonify(detector.get_status())
    
    @app.route("/api/threshold", methods=["POST"])
    def api_threshold():
        data = request.get_json()
        value = float(data.get("value", 0.85))
        detector.set_threshold(value)
        return jsonify({"threshold": detector.threshold})
    
    @app.route("/api/false-positive", methods=["POST"])
    def api_false_positive():
        detector.events.mark_false_positive()
        return jsonify(detector.events.stats)
    
    @app.route("/api/devices")
    def api_devices():
        from engine.audio_stream import AudioStream
        return jsonify(AudioStream.list_devices())
        
    @app.route("/api/clips")
    def api_clips():
        import sqlite3
        db_path = Path("data/live/metadata.db")
        if not db_path.exists():
            return jsonify([])
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT * FROM clips WHERE label = 'unreviewed' ORDER BY recorded_at DESC LIMIT 50")
        columns = [column[0] for column in c.description]
        results = []
        for row in c.fetchall():
            results.append(dict(zip(columns, row)))
        conn.close()
        return jsonify(results)

    @app.route("/api/clips/<clip_id>", methods=["POST"])
    def update_clip(clip_id):
        data = request.get_json()
        import sqlite3
        db_path = Path("data/live/metadata.db")
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("UPDATE clips SET label = ?, label_source = 'manual' WHERE clip_id = ?", (data.get("label"), clip_id))
        conn.commit()
        conn.close()
        return jsonify({"success": True})
        
    @app.route("/api/collection", methods=["POST"])
    def collection_mode():
        data = request.get_json()
        detector.collection_state = {
            "active": data.get("active", False),
            "session_id": data.get("session_id", ""),
            "prompt": data.get("prompt", ""),
            "label": data.get("label", "")
        }
        return jsonify({"success": True, "state": detector.collection_state})
        
    @app.route("/audio/<clip_id>")
    def serve_audio(clip_id):
        import os
        raw_dir = Path("data/live/raw").absolute()
        return send_from_directory(str(raw_dir), f"{clip_id}.wav")
    
    # ---- WebSocket events ----
    
    @socketio.on("connect")
    def on_connect():
        logger.info("Dashboard client connected")
    
    @socketio.on("disconnect")
    def on_disconnect():
        logger.info("[dim]Dashboard client disconnected")
    
    # ---- Real-time data push ----
    
    def push_data_loop():
        """Background thread that pushes real-time data to connected clients."""
        update_interval = config["dashboard"]["update_interval_ms"] / 1000.0
        
        while detector._running:
            try:
                status = detector.get_status()
                
                # Get mel spectrogram for visualization (downsampled)
                try:
                    raw_mel = detector.features.get_raw_mel()
                    # Downsample for network efficiency: take every 4th time step
                    mel_viz = raw_mel[:, ::4].tolist()
                except Exception:
                    mel_viz = []
                
                payload = {
                    "confidence": status["confidence"],
                    "smoothed": status["smoothed"],
                    "threshold": status["threshold"],
                    "inference_ms": status["inference_ms"],
                    "frames": status["frames_processed"],
                    "detections": status["detections"],
                    "recent": status["recent_detections"],
                    "mel": mel_viz,
                    "timestamp": time.time(),
                }
                
                socketio.emit("frame_data", payload)
            except Exception as e:
                logger.debug(f"Push error: {e}")
            
            time.sleep(update_interval)
    
    def start_detector_and_push():
        """Start the detector and the data push thread."""
        detector.start()
        push_thread = threading.Thread(target=push_data_loop, daemon=True)
        push_thread.start()
    
    return app, socketio, detector, start_detector_and_push


def run_dashboard(config_path: str = "config.yaml", model_path: str = None):
    """Launch the dashboard server with the detector."""
    config = load_config(config_path)
    host = config["dashboard"]["host"]
    port = config["dashboard"]["port"]
    
    app, socketio, detector, start_fn = create_app(config_path, model_path)
    
    # Start detector when first request comes in (or immediately)
    start_fn()
    
    logger.info(f"Dashboard running at http://localhost:{port}")
    
    try:
        socketio.run(app, host=host, port=port, debug=False, allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        pass
    finally:
        detector.stop()
