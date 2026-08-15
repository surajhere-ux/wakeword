import time
import uuid
import threading
import sqlite3
import json
import queue
import numpy as np
import soundfile as sf
from pathlib import Path
from utils.logger import get_logger

logger = get_logger("engine.capture")

class RollingCapture:
    """
    Maintains a rolling buffer of microphone audio.
    When a candidate event occurs, it waits for post-context,
    then saves a 3.5s clip to disk and writes metadata to SQLite.
    """
    def __init__(self, sample_rate=16000, pre_seconds=2.0, post_seconds=1.5, base_dir="data/live"):
        self.sample_rate = sample_rate
        self.pre_samples = int(pre_seconds * sample_rate)
        self.post_samples = int(post_seconds * sample_rate)
        self.total_samples = self.pre_samples + self.post_samples
        
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        
        self.db_path = self.base_dir / "metadata.db"
        self._init_db()
        
        # Buffer to keep pre_samples
        self.buffer_size = self.pre_samples + int(sample_rate * 2.0) # padding
        self.audio_buffer = np.zeros(self.buffer_size, dtype=np.float32)
        self.buffer_pos = 0
        self._lock = threading.Lock()
        
        # Capture queue and worker thread
        self.capture_queue = queue.Queue()
        self.running = True
        self.worker_thread = threading.Thread(target=self._capture_worker, daemon=True)
        self.worker_thread.start()
        
    def _init_db(self):
        """Initialize the SQLite database schema."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS clips (
                clip_id TEXT PRIMARY KEY,
                audio_path TEXT,
                recorded_at TEXT,
                session_id TEXT,
                source TEXT,
                speaker_id TEXT,
                device_id TEXT,
                candidate_type TEXT,
                raw_peak_score REAL,
                smoothed_peak_score REAL,
                threshold REAL,
                score_trace TEXT,
                candidate_start_ms INTEGER,
                candidate_end_ms INTEGER,
                stt_primary TEXT,
                stt_secondary TEXT,
                label TEXT,
                label_source TEXT,
                notes TEXT
            )
        """)
        conn.commit()
        conn.close()

    def push_audio(self, chunk: np.ndarray):
        """Feed live audio chunks into the rolling buffer."""
        with self._lock:
            n = len(chunk)
            if n >= self.buffer_size:
                self.audio_buffer[:] = chunk[-self.buffer_size:]
                self.buffer_pos = 0
            else:
                space = self.buffer_size - self.buffer_pos
                if n <= space:
                    self.audio_buffer[self.buffer_pos:self.buffer_pos + n] = chunk
                    self.buffer_pos += n
                else:
                    self.audio_buffer[self.buffer_pos:] = chunk[:space]
                    remaining = n - space
                    self.audio_buffer[:remaining] = chunk[space:]
                    self.buffer_pos = remaining

    def _get_recent_audio(self, duration_samples: int) -> np.ndarray:
        """Get the most recent samples from the rolling buffer."""
        if duration_samples > self.buffer_size:
            duration_samples = self.buffer_size
            
        out = np.zeros(duration_samples, dtype=np.float32)
        if self.buffer_pos >= duration_samples:
            out[:] = self.audio_buffer[self.buffer_pos - duration_samples : self.buffer_pos]
        else:
            part1 = duration_samples - self.buffer_pos
            out[:part1] = self.audio_buffer[-part1:]
            out[part1:] = self.audio_buffer[:self.buffer_pos]
        return out

    def trigger_capture(self, metadata: dict):
        """
        Called when a candidate is detected (trigger, near_miss, or background).
        Snapshots the pre-audio immediately, and queues the job to collect post-audio.
        """
        with self._lock:
            pre_audio = self._get_recent_audio(self.pre_samples).copy()
            
        job = {
            "clip_id": str(uuid.uuid4()),
            "pre_audio": pre_audio,
            "metadata": metadata,
            "trigger_time": time.time(),
            "target_time": time.time() + (self.post_samples / self.sample_rate)
        }
        self.capture_queue.put(job)
        logger.info(f"Queued capture {job['clip_id']} ({metadata.get('candidate_type')})")

    def _capture_worker(self):
        """Background thread that waits for post-audio and saves the clip."""
        pending_jobs = []
        while self.running:
            # Get new jobs
            try:
                while True:
                    job = self.capture_queue.get_nowait()
                    pending_jobs.append(job)
            except queue.Empty:
                pass
                
            # Process pending jobs
            now = time.time()
            remaining_jobs = []
            for job in pending_jobs:
                if now >= job["target_time"]:
                    self._finish_capture(job)
                else:
                    remaining_jobs.append(job)
            
            pending_jobs = remaining_jobs
            time.sleep(0.1)
            
    def _finish_capture(self, job):
        """Collect post audio, stitch it, save WAV and metadata."""
        with self._lock:
            post_audio = self._get_recent_audio(self.post_samples).copy()
            
        full_audio = np.concatenate([job["pre_audio"], post_audio])
        clip_id = job["clip_id"]
        audio_path = self.raw_dir / f"{clip_id}.wav"
        
        # Save WAV (16kHz mono PCM)
        sf.write(audio_path, full_audio, self.sample_rate, subtype='PCM_16')
        
        # Save Metadata
        meta = job["metadata"]
        
        # Ensure all fields exist
        row = (
            clip_id,
            str(audio_path.absolute()),
            meta.get("recorded_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
            meta.get("session_id", "default-session"),
            meta.get("source", "live_microphone"),
            meta.get("speaker_id", ""),
            meta.get("device_id", "default"),
            meta.get("candidate_type", "unknown"),
            meta.get("raw_peak_score", 0.0),
            meta.get("smoothed_peak_score", 0.0),
            meta.get("threshold", 0.85),
            json.dumps(meta.get("score_trace", [])),
            meta.get("candidate_start_ms", 0),
            meta.get("candidate_end_ms", 0),
            "", # stt_primary
            "", # stt_secondary
            "unreviewed", # label
            None, # label_source
            ""  # notes
        )
        
        try:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            c.execute("""
                INSERT INTO clips VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, row)
            conn.commit()
            conn.close()
            logger.info(f"Saved live clip: {audio_path.name}")
        except Exception as e:
            logger.error(f"Failed to save metadata for {clip_id}: {e}")

    def stop(self):
        self.running = False
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
