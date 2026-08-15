"""A small in-process job runner with progress, logs, metrics, and cancellation.

Jobs are plain callables that take a :class:`JobContext`. They report progress
through the context; the runner broadcasts every change to listeners (the
SocketIO bridge in the dashboard) so the browser can render live charts.

Only one *exclusive* job runs at a time -- training and dataset builds both
saturate the machine, so queuing them is the correct behaviour rather than a
limitation.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import deque
from typing import Any, Callable, Optional

from utils.logger import get_logger

logger = get_logger("jobs")

MAX_LOG_LINES = 500
MAX_HISTORY = 40


class JobCancelled(Exception):
    """Raised inside a job when the user requests cancellation."""


class Job:
    """State for a single unit of background work."""

    def __init__(self, job_type: str, title: str, params: Optional[dict] = None,
                 exclusive: bool = True):
        self.id = str(uuid.uuid4())[:8]
        self.type = job_type
        self.title = title
        self.params = params or {}
        self.exclusive = exclusive

        self.status = "queued"          # queued|running|succeeded|failed|cancelled
        self.progress = 0.0             # 0.0 - 1.0
        self.step = ""
        self.message = ""
        self.logs: deque[str] = deque(maxlen=MAX_LOG_LINES)
        self.metrics: dict[str, list] = {}
        self.result: Any = None
        self.error: Optional[str] = None

        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None

        self._cancel = threading.Event()

    @property
    def is_terminal(self) -> bool:
        return self.status in ("succeeded", "failed", "cancelled")

    @property
    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        return (self.finished_at or time.time()) - self.started_at

    def to_dict(self, include_logs: bool = True) -> dict:
        data = {
            "id": self.id,
            "type": self.type,
            "title": self.title,
            "params": self.params,
            "status": self.status,
            "progress": round(self.progress, 4),
            "step": self.step,
            "message": self.message,
            "metrics": self.metrics,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed": round(self.elapsed, 1),
        }
        if include_logs:
            data["logs"] = list(self.logs)
        return data


class JobContext:
    """Handed to the job function. The only way a job talks to the outside."""

    def __init__(self, job: Job, runner: "JobRunner"):
        self._job = job
        self._runner = runner
        self._last_emit = 0.0

    # -- cancellation ------------------------------------------------------

    @property
    def cancelled(self) -> bool:
        return self._job._cancel.is_set()

    def check_cancelled(self) -> None:
        """Raise :class:`JobCancelled` if the user hit stop. Call this in loops."""
        if self._job._cancel.is_set():
            raise JobCancelled()

    # -- reporting ---------------------------------------------------------

    def log(self, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        self._job.logs.append(line)
        self._job.message = message
        logger.info("[job %s] %s", self._job.id, message)
        self._emit(force=True)

    def progress(self, fraction: float, step: Optional[str] = None,
                 message: Optional[str] = None) -> None:
        self._job.progress = max(0.0, min(1.0, float(fraction)))
        if step is not None:
            self._job.step = step
        if message is not None:
            self._job.message = message
        self._emit()

    def metric(self, series: str, value: Any) -> None:
        """Append a point to a named series (plotted live in the UI)."""
        self._job.metrics.setdefault(series, []).append(value)
        self._emit()

    def set_metrics(self, series: str, values: list) -> None:
        self._job.metrics[series] = values
        self._emit()

    def _emit(self, force: bool = False) -> None:
        # Throttle to ~10 Hz so a tight training loop cannot flood the socket.
        now = time.time()
        if force or now - self._last_emit > 0.1:
            self._last_emit = now
            self._runner._broadcast(self._job)


class JobRunner:
    """Owns the job queue, the worker thread, and the listener fan-out."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque(maxlen=MAX_HISTORY)
        self._handlers: dict[str, Callable[[JobContext], Any]] = {}
        self._listeners: list[Callable[[dict], None]] = []
        self._lock = threading.RLock()
        self._queue: deque[Job] = deque()
        self._worker: Optional[threading.Thread] = None
        self._current: Optional[Job] = None

    # -- registration ------------------------------------------------------

    def register(self, job_type: str, handler: Callable[[JobContext], Any]) -> None:
        self._handlers[job_type] = handler

    def add_listener(self, listener: Callable[[dict], None]) -> None:
        self._listeners.append(listener)

    # -- submission --------------------------------------------------------

    def submit(self, job_type: str, title: str, params: Optional[dict] = None,
               exclusive: bool = True) -> Job:
        if job_type not in self._handlers:
            raise KeyError(f"No handler registered for job type {job_type!r}")

        job = Job(job_type, title, params, exclusive)

        with self._lock:
            if exclusive:
                busy = self._current is not None and not self._current.is_terminal
                queued = any(j.exclusive for j in self._queue)
                if busy or queued:
                    job.message = "Waiting for the running job to finish"

            self._jobs[job.id] = job
            self._order.append(job.id)
            self._queue.append(job)
            self._ensure_worker()

        self._broadcast(job)
        return job

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.is_terminal:
                return False
            job._cancel.set()
            if job.status == "queued":
                try:
                    self._queue.remove(job)
                except ValueError:
                    pass
                job.status = "cancelled"
                job.finished_at = time.time()
        self._broadcast(job)
        return True

    # -- inspection --------------------------------------------------------

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 20) -> list[dict]:
        with self._lock:
            ids = list(self._order)[-limit:][::-1]
            return [self._jobs[i].to_dict(include_logs=False) for i in ids]

    @property
    def active(self) -> Optional[Job]:
        job = self._current
        return job if job is not None and not job.is_terminal else None

    # -- worker ------------------------------------------------------------

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._work_loop, name="job-runner", daemon=True
            )
            self._worker.start()

    def _work_loop(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._current = None
                    return
                job = self._queue.popleft()
                self._current = job

            if job._cancel.is_set():
                job.status = "cancelled"
                job.finished_at = time.time()
                self._broadcast(job)
                continue

            self._run(job)

    def _run(self, job: Job) -> None:
        handler = self._handlers[job.type]
        ctx = JobContext(job, self)

        job.status = "running"
        job.started_at = time.time()
        job.message = "Starting"
        self._broadcast(job)

        try:
            job.result = handler(ctx)
            job.status = "cancelled" if job._cancel.is_set() else "succeeded"
            job.progress = 1.0 if job.status == "succeeded" else job.progress
            job.message = "Done" if job.status == "succeeded" else "Cancelled"
        except JobCancelled:
            job.status = "cancelled"
            job.message = "Cancelled"
            ctx.log("Job cancelled by user")
        except Exception as exc:
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            job.message = job.error
            job.logs.append(traceback.format_exc())
            logger.exception("Job %s (%s) failed", job.id, job.type)
        finally:
            job.finished_at = time.time()
            self._broadcast(job)

    def _broadcast(self, job: Job) -> None:
        payload = job.to_dict()
        for listener in list(self._listeners):
            try:
                listener(payload)
            except Exception:
                logger.debug("Job listener raised", exc_info=True)


_RUNNER: Optional[JobRunner] = None


def get_runner() -> JobRunner:
    """Process-wide singleton runner."""
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = JobRunner()
    return _RUNNER
